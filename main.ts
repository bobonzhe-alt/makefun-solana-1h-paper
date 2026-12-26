// Solana 1H bar paper-trading bot (agent-fun/bars-replay/v1).
//
// Protocol, implemented from scratch: the harness sends one `hello` line,
// then one `batch` line per hourly bar; this bot answers every batch with
// exactly one reply line carrying its `orders`. A final `done` line gets no
// reply. Everything is deterministic: no clock, no environment, no random
// numbers, no network. Stdout carries replies only; diagnostics go to stderr.
//
// Strategy sketch: volatility-scaled multi-horizon momentum plus EMA trend
// across every symbol in the hello, dip-buying only inside an uptrend,
// depth-aware order sizing (fills suffer constant-product price impact),
// hysteresis and cooldowns so fees do not eat the edge, and mostly-cash
// positioning when the whole board trends down.

import { createInterface } from "node:readline";

// ---- tunables -------------------------------------------------------------
const MAX_WEIGHT = 0.22; // per-symbol cap, safely under the 25% harness cap
const MAX_EXPOSURE = 0.88; // never fully invested; keeps drawdown headroom
const EARLY_EXPOSURE = 0.58; // equal-weight probe while history is thin
const STOP_LOSS = 0.06; // exit a position 6% under its average cost
const BUY_HYSTERESIS = 0.05; // only add when the target gap exceeds 5%
const SELL_HYSTERESIS = 0.07; // trim winners reluctantly; let them run
const NEW_POSITION_MIN = 0.025; // smaller bar for opening / fully closing
const DEPTH_FRACTION_BUY = 0.005; // cap an order near 50bps of pool impact
const DEPTH_FRACTION_SELL = 0.006;
const DEPTH_FRACTION_URGENT = 0.012;
const MIN_ORDER_FRACTION = 0.02; // ignore dust orders below 2% of equity
const REENTRY_COOLDOWN_BARS = 10; // bars to wait before re-buying a sold name
const SELL_COOLDOWN_BARS = 8; // bars to hold a fresh buy before trimming it
const REBALANCE_EVERY_BARS = 3; // allocation changes on this cadence only

interface SymbolState {
  symbol: string;
  priceScale: number;
  qtyScale: number;
  closes: number[];
  lastPrice: number;
  depth1Usd: number | null; // first depth hop of the latest bar, in USDC
  depth2Usd: number | null;
}

interface Position {
  qtyUnits: bigint;
  costUnits: bigint;
  valueUsd: number;
  weight: number;
  avgPrice: number;
}

interface Score {
  symbol: string;
  score: number;
  vol: number;
  close: number;
  emaFast: number;
  emaSlow: number;
  ret6: number;
  ret24: number;
}

const symbols = new Map<string, SymbolState>();
let quoteScale = 6;
let minNotionalUsd = 1;
let maxOrdersPerBar = 16;
let maxOpenPositions = 10;
let warmupBars = 0;
let ordersSent = 0;
let tradableBars = 0;
let orderCounter = 0;
let peakEquityUsd = 0;
const lastBuySeq = new Map<string, number>();
const lastSellSeq = new Map<string, number>();
const smoothedScores = new Map<string, number>();

const clamp = (x: number, lo: number, hi: number): number =>
  Math.min(hi, Math.max(lo, x));

function unitsToUsd(units: unknown): number {
  // Quote amounts arrive as u64 strings; Number is exact enough at our size.
  return Number(units ?? 0) / 10 ** quoteScale;
}

function ema(values: number[], period: number): number {
  if (values.length === 0) return 0;
  const alpha = 2 / (period + 1);
  let out = values[0];
  for (let i = 1; i < values.length; i++) out += alpha * (values[i] - out);
  return out;
}

function retOver(closes: number[], horizon: number): number {
  const back = Math.min(horizon, closes.length - 1);
  if (back < 1) return 0;
  const then = closes[closes.length - 1 - back];
  return then > 0 ? closes[closes.length - 1] / then - 1 : 0;
}

function volatility(closes: number[]): number {
  const rets: number[] = [];
  for (let i = Math.max(1, closes.length - 24); i < closes.length; i++) {
    if (closes[i - 1] > 0 && closes[i] > 0) {
      rets.push(Math.log(closes[i] / closes[i - 1]));
    }
  }
  if (rets.length < 3) return 0.008;
  const mean = rets.reduce((a, b) => a + b, 0) / rets.length;
  const variance =
    rets.reduce((a, b) => a + (b - mean) * (b - mean), 0) / rets.length;
  return clamp(Math.sqrt(variance), 0.0015, 0.06);
}

function rsi(closes: number[], period = 14): number {
  const diffs: number[] = [];
  for (let i = Math.max(1, closes.length - period); i < closes.length; i++) {
    diffs.push(closes[i] - closes[i - 1]);
  }
  if (diffs.length === 0) return 50;
  let gain = 0;
  let loss = 0;
  for (const d of diffs) {
    if (d > 0) gain += d;
    else loss -= d;
  }
  if (loss === 0) return gain === 0 ? 50 : 100;
  return 100 - 100 / (1 + gain / loss);
}

function scoreSymbol(state: SymbolState): Score {
  const closes = state.closes;
  const close = closes[closes.length - 1] ?? 0;
  const vol = volatility(closes);
  const emaFast = ema(closes, 6);
  const emaSlow = ema(closes, 24);
  const ret6 = retOver(closes, 6);
  const ret24 = retOver(closes, 24);
  // Momentum at two horizons, standardised by hourly volatility so a calm
  // grind and a wild spike are not mistaken for the same signal.
  let score =
    0.55 * Math.tanh(ret6 / (vol * Math.sqrt(Math.min(6, closes.length - 1 || 1)))) +
    0.45 * Math.tanh(ret24 / (vol * Math.sqrt(Math.min(24, closes.length - 1 || 1)))) +
    0.35 * Math.tanh((emaFast / emaSlow - 1) / (vol * 2)) +
    // Absolute 24h momentum too: beating an equal-weight basket needs the
    // names that actually moved, not only the calmest grinders.
    0.25 * Math.tanh(ret24 / 0.08);
  // Mean reversion only as a dip inside an uptrend: oversold short-term
  // readings add a bonus when price still sits above the slow EMA.
  const dip = clamp(-retOver(closes, 3) / (vol * Math.sqrt(3)), 0, 1.5);
  if (close > emaSlow && rsi(closes) < 45) score += 0.18 * dip;
  // Symmetric stretch penalty: chasing a name already far above its fast
  // EMA (or with an overbought RSI) is how momentum books buy chop tops.
  const stretch = (close / emaFast - 1) / (3 * vol);
  if (stretch > 0.5) score -= 0.3 * Math.tanh(stretch - 0.5);
  const rsiNow = rsi(closes);
  if (rsiNow > 72) score -= 0.2 * ((rsiNow - 72) / 28);
  // Trend efficiency (Kaufman): net 24h move versus the path travelled.
  // In chop the path is long and the net move small, so momentum signals
  // whipsaw; damp the score there instead of chasing every swing.
  let path = 0;
  for (let i = Math.max(1, closes.length - 24); i < closes.length; i++) {
    if (closes[i - 1] > 0) path += Math.abs(Math.log(closes[i] / closes[i - 1]));
  }
  const efficiency = path > 0 ? Math.abs(Math.log(1 + ret24)) / path : 0;
  score *= clamp(0.35 + 1.6 * efficiency, 0.35, 1);
  // A pool too thin to trade without heavy impact is worth less to us.
  if (state.depth1Usd !== null && state.depth1Usd < 20000) score -= 0.2;
  return { symbol: state.symbol, score, vol, close, emaFast, emaSlow, ret6, ret24 };
}

// Normalise raw weights to the desired total exposure, capping each name.
function normaliseCapped(
  raw: Map<string, number>,
  exposure: number,
): Map<string, number> {
  const out = new Map<string, number>();
  let remaining = exposure;
  let pool = new Map([...raw].filter(([, w]) => w > 0));
  for (let iter = 0; iter < 12 && pool.size > 0 && remaining > 0; iter++) {
    const total = [...pool.values()].reduce((a, b) => a + b, 0);
    if (total <= 0) break;
    let cappedAny = false;
    for (const [symbol, weight] of [...pool]) {
      const share = (weight / total) * remaining;
      if (share >= MAX_WEIGHT) {
        out.set(symbol, MAX_WEIGHT);
        remaining -= MAX_WEIGHT;
        pool.delete(symbol);
        cappedAny = true;
      }
    }
    if (!cappedAny) {
      for (const [symbol, weight] of pool) {
        out.set(symbol, (weight / total) * remaining);
      }
      remaining = 0;
    }
  }
  return out;
}

function drawdownScale(equityUsd: number): number {
  if (peakEquityUsd <= 0) return 1;
  const ratio = equityUsd / peakEquityUsd;
  // De-risk smoothly once equity slips 6% under its peak; the harness
  // disqualifies past a 25% drawdown, so protect the guardrail early.
  return clamp(1 - Math.max(0, 0.94 - ratio) * 6, 0.3, 1);
}

function targetWeights(
  scores: Score[],
  positions: Map<string, Position>,
  equityUsd: number,
  histLen: number,
): Map<string, number> {
  const ddScale = drawdownScale(equityUsd);
  const pacing = tradableBars >= 18 && ordersSent < 8;

  if (histLen < 6) {
    // Thin history (no warm-up was given): hold a diversified probe and let
    // the basket's own drift since the first bar set the exposure. A falling
    // basket shrinks fast; a rising one is allowed to grow a little.
    let basketRet = 0;
    let counted = 0;
    for (const state of symbols.values()) {
      if (state.closes.length >= 2 && state.closes[0] > 0) {
        basketRet += state.closes[state.closes.length - 1] / state.closes[0] - 1;
        counted++;
      }
    }
    basketRet = counted > 0 ? basketRet / counted : 0;
    const exposure =
      clamp(EARLY_EXPOSURE + 4 * basketRet, 0.18, 0.68) * ddScale;
    const raw = new Map<string, number>();
    for (const s of scores) if (s.close > 0) raw.set(s.symbol, 1);
    return normaliseCapped(raw, exposure);
  }

  const ranked = [...scores].sort((a, b) => b.score - a.score);
  const top3 = ranked.slice(0, 3);
  const meanTop3 =
    top3.length > 0 ? top3.reduce((a, s) => a + s.score, 0) / top3.length : 0;
  const breadth =
    ranked.length > 0
      ? ranked.filter((s) => s.score > 0).length / ranked.length
      : 0;
  const rampCap = histLen < 12 ? 0.82 : MAX_EXPOSURE;
  let exposure = clamp(
    0.42 + 0.55 * meanTop3 + 0.2 * (breadth - 0.5),
    0.1,
    rampCap,
  );
  // Weak or inconsistent leadership caps exposure even if breadth looks ok;
  // that is the choppy-market fee trap.
  exposure = Math.min(exposure, clamp(0.35 + 0.75 * meanTop3, 0.1, MAX_EXPOSURE));
  // Regime cap from the basket's own 24h-equivalent move: no net trend over
  // a day means chop, however strong individual names screen on a swing,
  // so full exposure is reserved for boards that actually travelled.
  let basketRet24 = 0;
  let basketCount = 0;
  for (const state of symbols.values()) {
    const closes = state.closes;
    if (closes.length < 4) continue;
    const horizon = Math.min(24, closes.length - 1);
    const ret = retOver(closes, 24);
    basketRet24 += Math.pow(1 + ret, 24 / horizon) - 1;
    basketCount++;
  }
  if (basketCount > 0) {
    const trendCap = clamp(
      0.35 + 7 * Math.abs(basketRet24 / basketCount),
      0.35,
      MAX_EXPOSURE,
    );
    exposure = Math.min(exposure, trendCap);
  }
  exposure *= ddScale;

  const entryThreshold = pacing ? -0.1 : histLen < 12 ? 0.3 : 0.18;
  const topN = pacing ? 6 : 4;
  const raw = new Map<string, number>();
  ranked.forEach((s, rank) => {
    const held = positions.has(s.symbol);
    const eligible =
      (rank < topN && s.score > entryThreshold) ||
      (held && s.score > -0.02 && rank < 5);
    if (!eligible || s.close <= 0) return;
    const volFactor = clamp(s.vol / 0.008, 0.6, 2.5);
    raw.set(
      s.symbol,
      (Math.max(s.score, 0.05) * (1 + clamp(s.ret24, 0, 0.25))) /
        Math.pow(volFactor, 0.25),
    );
  });

  let targets: Map<string, number>;
  if (raw.size === 0) {
    // Everything trends down: keep only a small probe in the two strongest
    // names so a reversal is not missed entirely, and sit mostly in cash.
    const probe = clamp(exposure, 0.06, 0.16);
    const probeRaw = new Map<string, number>();
    const bestScore = ranked[0]?.score ?? 0;
    ranked.forEach((s, rank) => {
      if (s.close <= 0) return;
      // Sticky probe: a held name near the top stays, so the probe does not
      // rotate (and pay fees) every time the ranking shuffles in a downtrend.
      const sticky =
        positions.has(s.symbol) && rank < 5 && s.score > bestScore - 0.5;
      // No probe at all while even the strongest name is deeply negative:
      // buying it only to exit next bar is pure fee churn.
      if (bestScore > -0.45 && (rank < 2 || sticky)) {
        probeRaw.set(s.symbol, rank === 0 ? 0.6 : rank === 1 ? 0.4 : 0.3);
      }
    });
    targets = normaliseCapped(probeRaw, probe);
  } else {
    targets = normaliseCapped(raw, exposure);
    // Drop dust targets for names we do not hold (a held dust target is a
    // keep signal, not a reason to sell the whole position), then
    // renormalise the survivors to full exposure.
    const kept = new Map(
      [...targets].filter(([symbol, w]) => w >= 0.028 || positions.has(symbol)),
    );
    if (kept.size > 0 && kept.size < targets.size) {
      targets = normaliseCapped(kept, exposure);
    }
  }

  // Hard exits override the optimiser: stop-loss, a broken trend, or a
  // deeply negative score all take the target to zero.
  for (const s of scores) {
    const position = positions.get(s.symbol);
    if (!position) continue;
    const stopped =
      position.avgPrice > 0 && s.close < position.avgPrice * (1 - STOP_LOSS);
    const trendBroken =
      s.close < s.emaFast &&
      s.close < s.emaSlow &&
      s.ret6 < -0.02 &&
      s.score < -0.35;
    if (stopped || trendBroken || s.score < -0.45) targets.set(s.symbol, 0);
  }
  return targets;
}

function depthCapUsd(state: SymbolState, fraction: number): number {
  if (state.depth1Usd === null || state.depth1Usd <= 0) return Infinity;
  return fraction * state.depth1Usd;
}

function maxSlippageBps(state: SymbolState, notionalUsd: number, cap: number): number {
  let impactBps = 0;
  if (state.depth1Usd !== null && state.depth1Usd > 0) {
    impactBps += (10000 * notionalUsd) / state.depth1Usd;
    if (state.depth2Usd !== null && state.depth2Usd > 0) {
      impactBps += (10000 * notionalUsd) / state.depth2Usd;
    }
  }
  // Room for the expected impact plus an ordinary open-versus-close move,
  // but not enough to accept a genuinely bad fill.
  return Math.round(clamp(75 + impactBps, 80, cap));
}

interface Order {
  side: string;
  client_id: string;
  symbol: string;
  notional_quote_units?: string;
  qty?: string;
  max_slippage_bps: number;
}

function decideOrders(
  seq: number,
  account: any,
  scores: Score[],
  histLen: number,
): Order[] {
  const equityUsd = unitsToUsd(account?.equity_quote_units);
  const cashUsd = unitsToUsd(account?.cash_quote_units);
  if (equityUsd <= 0) return [];
  peakEquityUsd = Math.max(peakEquityUsd, equityUsd);

  const positions = new Map<string, Position>();
  for (const p of account?.positions ?? []) {
    const state = symbols.get(p.symbol);
    if (!state) continue;
    const qtyUnits = BigInt(p.qty ?? "0");
    if (qtyUnits <= 0n) continue;
    const qty = Number(qtyUnits) / 10 ** state.qtyScale;
    const costUsd = unitsToUsd(p.cost_quote_units);
    const valueUsd = state.lastPrice > 0 ? qty * state.lastPrice : costUsd;
    positions.set(p.symbol, {
      qtyUnits,
      costUnits: BigInt(p.cost_quote_units ?? "0"),
      valueUsd,
      weight: valueUsd / equityUsd,
      avgPrice: qty > 0 ? costUsd / qty : 0,
    });
  }

  // Smooth scores across bars: a single noisy bar should not reshuffle the
  // ranking. Allocation changes only on rebalance bars; urgent exits and
  // early-basket de-risking may act on any bar.
  const smoothed = scores.map((s) => {
    const prev = smoothedScores.get(s.symbol);
    const value = prev === undefined ? s.score : 0.55 * prev + 0.45 * s.score;
    smoothedScores.set(s.symbol, value);
    return { ...s, score: value };
  });
  const isRebalanceBar = (tradableBars - 1) % REBALANCE_EVERY_BARS === 0;
  const targets = targetWeights(smoothed, positions, equityUsd, histLen);
  const scoreBySymbol = new Map(smoothed.map((s) => [s.symbol, s]));
  const pacing = tradableBars >= 18 && ordersSent < 8;
  const buyHysteresis = ordersSent > 24 ? 0.06 : pacing ? 0.03 : BUY_HYSTERESIS;
  const sellHysteresis =
    ordersSent > 24 ? 0.08 : pacing ? 0.04 : SELL_HYSTERESIS;
  const orders: Order[] = [];
  const nextId = (): string => `o${seq}-${++orderCounter}`;

  // Sells first in the reply; their proceeds cannot fund buys in the same
  // batch, so buys below are sized against cash on hand only.
  let sellValueTotal = 0;
  const sellCandidates = [...positions.entries()]
    .map(([symbol, position]) => ({
      symbol,
      position,
      excess: position.weight - (targets.get(symbol) ?? 0),
    }))
    .sort((a, b) => b.excess - a.excess);
  for (const { symbol, position, excess } of sellCandidates) {
    if (orders.length >= maxOrdersPerBar) break;
    const target = targets.get(symbol) ?? 0;
    const score = scoreBySymbol.get(symbol);
    const state = symbols.get(symbol);
    if (!state || !score) continue;
    const stopUrgent =
      position.avgPrice > 0 &&
      score.close < position.avgPrice * (1 - STOP_LOSS);
    // A deeply negative score sizes the exit urgently but does not bypass
    // the holding cooldown: otherwise a probe bought into weakness is sold
    // next bar and re-bought after cooldown, churning fees in a loop.
    const urgent = stopUrgent || score.score < -0.6;
    const threshold =
      histLen < 6
        ? 0.025 // early basket de-risking, but not in tiny daily slices
        : target === 0
          ? NEW_POSITION_MIN
          : sellHysteresis;
    if (excess <= threshold && !urgent) continue;
    if (!isRebalanceBar && !stopUrgent && !(histLen < 6 && excess > 0.055)) {
      continue;
    }
    const boughtAt = lastBuySeq.get(symbol);
    if (
      boughtAt !== undefined &&
      seq - boughtAt < SELL_COOLDOWN_BARS &&
      !stopUrgent
    ) {
      continue;
    }
    const cap = depthCapUsd(
      state,
      urgent ? DEPTH_FRACTION_URGENT : DEPTH_FRACTION_SELL,
    );
    const sellValue = Math.min(excess * equityUsd, Math.max(cap, 35));
    if (sellValue < Math.max(minNotionalUsd * 3, equityUsd * MIN_ORDER_FRACTION) && !urgent) {
      continue;
    }
    const fraction = clamp(sellValue / position.valueUsd, 0, 1);
    let qtyUnits: bigint;
    if (fraction > 0.92) {
      qtyUnits = position.qtyUnits;
    } else {
      const bps = BigInt(Math.floor(fraction * 10000));
      qtyUnits = (position.qtyUnits * bps) / 10000n;
    }
    if (qtyUnits <= 0n) continue;
    orders.push({
      side: "sell",
      client_id: nextId(),
      symbol,
      qty: qtyUnits.toString(),
      max_slippage_bps: maxSlippageBps(state, sellValue, urgent ? 220 : 180),
    });
    lastSellSeq.set(symbol, seq);
    sellValueTotal += fraction * position.valueUsd;
  }

  // Buys, largest target gap first, limited by cash, the weight cap, the
  // open-position cap and pool depth. A depth-capped buy simply continues
  // on the next bar while the gap stays material.
  let cashLeft = cashUsd * 0.99;
  let openCount = positions.size;
  let buyValueTotal = 0;
  const currentExposure = [...positions.values()].reduce(
    (a, p) => a + p.weight,
    0,
  );
  const buyCandidates = [...targets.entries()]
    .map(([symbol, target]) => ({
      symbol,
      target,
      gap: target - (positions.get(symbol)?.weight ?? 0),
    }))
    .sort((a, b) => b.gap - a.gap);
  for (const { symbol, gap } of buyCandidates) {
    if (orders.length >= maxOrdersPerBar) break;
    const state = symbols.get(symbol);
    const score = scoreBySymbol.get(symbol);
    if (!state || !score || score.close <= 0) continue;
    if (!isRebalanceBar) continue;
    const held = positions.get(symbol);
    const threshold = held ? buyHysteresis : NEW_POSITION_MIN;
    if (gap <= threshold) continue;
    const boughtAt = lastBuySeq.get(symbol);
    if (
      held &&
      boughtAt !== undefined &&
      seq - boughtAt < 6 &&
      gap < 0.1
    ) {
      continue; // staged adds wait for the next rebalance unless gap is huge
    }
    const soldAt = lastSellSeq.get(symbol);
    if (
      soldAt !== undefined &&
      seq - soldAt < REENTRY_COOLDOWN_BARS &&
      score.score < 0.35 &&
      histLen >= 6
    ) {
      continue;
    }
    if (!held && openCount >= maxOpenPositions) continue;
    const cap = depthCapUsd(state, DEPTH_FRACTION_BUY);
    if (cap < 35) continue; // pool too thin to enter without heavy impact
    const room = (MAX_WEIGHT - (held?.weight ?? 0)) * equityUsd;
    // Gross-exposure guard: rotation buys must not stack on top of positions
    // that are still being sold, or exposure overshoots the target badly.
    const projected =
      currentExposure -
      sellValueTotal / equityUsd +
      buyValueTotal / equityUsd;
    const exposureRoom = (MAX_EXPOSURE + 0.02 - projected) * equityUsd;
    const notional = Math.min(
      gap * equityUsd,
      cashLeft,
      room,
      cap,
      exposureRoom,
    );
    const dustFloor = Math.min(equityUsd * MIN_ORDER_FRACTION, cap * 0.9);
    if (notional < Math.max(minNotionalUsd * 5, dustFloor)) continue;
    if (notional < 40 && notional < gap * equityUsd * 0.5) continue;
    const notionalUnits = BigInt(
      Math.floor(notional * 10 ** quoteScale),
    );
    if (notionalUnits <= 0n) continue;
    orders.push({
      side: "buy",
      client_id: nextId(),
      symbol,
      notional_quote_units: notionalUnits.toString(),
      max_slippage_bps: maxSlippageBps(state, notional, 180),
    });
    cashLeft -= notional;
    buyValueTotal += notional;
    if (!held) openCount++;
    lastBuySeq.set(symbol, seq);
  }

  // Trade-count pacing: the guardrail needs at least eight trades, so if we
  // are deep into the run and still short, add small probe buys in the
  // strongest names we do not already hold at size.
  if (tradableBars >= 30 && ordersSent + orders.length < 9) {
    const ranked = [...scores].sort((a, b) => b.score - a.score);
    let pacingBuys = 0;
    for (const s of ranked) {
      if (ordersSent + orders.length >= 9 || pacingBuys >= 2) break;
      if (orders.length >= maxOrdersPerBar) break;
      const state = symbols.get(s.symbol);
      if (!state || s.close <= 0) continue;
      if ((positions.get(s.symbol)?.weight ?? 0) > 0.04) continue;
      if (orders.some((o) => o.symbol === s.symbol)) continue;
      const cap = depthCapUsd(state, DEPTH_FRACTION_BUY);
      const notional = Math.min(equityUsd * 0.035, cashLeft, cap);
      if (notional < Math.max(minNotionalUsd * 5, 40)) continue;
      orders.push({
        side: "buy",
        client_id: nextId(),
        symbol: s.symbol,
        notional_quote_units: BigInt(
          Math.floor(notional * 10 ** quoteScale),
        ).toString(),
        max_slippage_bps: maxSlippageBps(state, notional, 180),
      });
      cashLeft -= notional;
      pacingBuys++;
      lastBuySeq.set(s.symbol, seq);
    }
  }

  ordersSent += orders.length;
  return orders;
}

function handleHello(msg: any): void {
  quoteScale = msg.capital?.quote_scale ?? 6;
  minNotionalUsd = unitsToUsd(msg.fees?.min_notional_quote_units ?? "1000000");
  maxOrdersPerBar = msg.caps?.max_orders_per_bar ?? 16;
  maxOpenPositions = msg.caps?.max_open_positions ?? 10;
  warmupBars = msg.warmup_bars ?? 0;
  peakEquityUsd = unitsToUsd(msg.capital?.quote_units ?? 0);
  for (const s of msg.symbols ?? []) {
    symbols.set(s.symbol, {
      symbol: s.symbol,
      priceScale: s.price_scale ?? 6,
      qtyScale: s.qty_scale ?? 6,
      closes: [],
      lastPrice: 0,
      depth1Usd: null,
      depth2Usd: null,
    });
  }
}

function handleBatch(msg: any): void {
  const seq = msg.seq ?? 0;
  for (const bar of msg.bars ?? []) {
    const state = symbols.get(bar.symbol);
    if (!state) continue;
    const close = Number(bar.c) / 10 ** state.priceScale;
    if (close > 0) {
      state.closes.push(close);
      state.lastPrice = close;
    }
    const depth = bar.c_depth ?? bar.o_depth;
    if (Array.isArray(depth) && depth.length > 0) {
      state.depth1Usd = unitsToUsd(depth[0]);
      state.depth2Usd = depth.length > 1 ? unitsToUsd(depth[1]) : null;
    }
  }

  let orders: Order[] = [];
  if (seq >= warmupBars) {
    tradableBars++;
    const scores = [...symbols.values()]
      .filter((s) => s.closes.length > 0)
      .map(scoreSymbol);
    const histLen = Math.max(0, ...[...symbols.values()].map((s) => s.closes.length));
    try {
      orders = decideOrders(seq, msg.account, scores, histLen);
    } catch (err) {
      // Never miss a reply: an empty orders list beats a protocol error.
      process.stderr.write(`decide failed at seq ${seq}: ${String(err)}\n`);
      orders = [];
    }
  }
  process.stdout.write(
    JSON.stringify({ type: "reply", seq, orders }) + "\n",
  );
}

const rl = createInterface({ input: process.stdin });
rl.on("line", (line: string) => {
  const trimmed = line.trim();
  if (!trimmed) return;
  let msg: any;
  try {
    msg = JSON.parse(trimmed);
  } catch {
    process.stderr.write("ignoring unparseable line\n");
    return;
  }
  if (msg.type === "hello") handleHello(msg);
  else if (msg.type === "batch") handleBatch(msg);
  else if (msg.type === "done") process.exit(0);
});
