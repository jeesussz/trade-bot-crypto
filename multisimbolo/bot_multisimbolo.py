import ccxt
import time
import pandas as pd
import pandas_ta as ta
import sys
import os
import csv
import json

# Allow importing configuracion.py from the parent directory
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_BASE_DIR))
import configuracion
from datetime import datetime, timezone

# ============================================================
# MULTI-SYMBOL BOT — Trades up to 3 pairs simultaneously
# Capital: ~$18 USDC → 3 positions of $6 each
# ============================================================

exchange = ccxt.binance({
    'apiKey': configuracion.API_KEY,
    'secret': configuracion.API_SECRET,
    'options': {'defaultType': 'spot'},
    'enableRateLimit': True
})

# --- MAIN CONFIGURATION ---
SIMBOLOS_ESCANEAR = [
    'SOL/USDC', 'BTC/USDC', 'ETH/USDC',
    'BNB/USDC', 'XRP/USDC', 'ADA/USDC',
    'AVAX/USDC', 'LINK/USDC', 'DOT/USDC'
]
TIMEFRAME            = '1h'
MAX_POSICIONES       = 3          # Maximum simultaneous positions
CAPITAL_POR_POSICION = 6.0        # USD per trade
STOP_LOSS_PCT        = 0.02       # 2% stop loss
TAKE_PROFIT_PCT      = 0.03       # 3% take profit
TRAILING_TRIGGER     = 0.015      # Activates trailing after +1.5%
TRAILING_OFFSET      = 0.008      # Trailing stop 0.8% below peak
MAX_HOLD_HORAS       = 24         # Maximum hours in position
MAX_OPS_DIA          = 6          # Total operations per day
MAX_PERDIDA_DIA_PCT  = 0.015      # Stop if daily losses exceed 1.5% of capital
COOLDOWN_SIMBOLO_SEG = 3600       # 1h cooldown on same symbol after exit
PAUSA_RACHA_PERDIDAS = 2          # Pause after N consecutive losses
PAUSA_DURACION_SEG   = 1800       # 30 min pause duration

# --- Strategy indicators ---
SMA_RAPIDA   = 20
SMA_LENTA    = 50
RSI_ENTRADA  = 48
ADX_ENTRADA  = 12
VELAS_HIST   = 100   # candles to fetch per symbol

# --- Logging ---
CSV_LOG = os.path.join(_BASE_DIR, 'registro_multisimbolo.csv')
ESTADO_FILE = os.path.join(_BASE_DIR, 'estado_multisimbolo.json')
MODO_SIMULACION = False  # LIVE

# ============================================================
# GLOBAL STATE
# ============================================================
posiciones_activas = {}   # {symbol: {cantidad, precio_entrada, pico, ts_entrada, sl, tp}}
cooldowns = {}            # {symbol: release_timestamp}
ops_hoy = 0
perdidas_hoy_usd = 0.0
perdidas_consecutivas = 0
capital_inicial_dia = 0.0
en_pausa = False
ts_fin_pausa = 0
ts_inicio_dia = 0.0

def obtener_timestamp_utc():
    return datetime.now(timezone.utc)

def inicializar_dia(saldo):
    global ops_hoy, perdidas_hoy_usd, perdidas_consecutivas, capital_inicial_dia, ts_inicio_dia
    hoy = datetime.now(timezone.utc).date()
    if ts_inicio_dia != str(hoy):
        ops_hoy = 0
        perdidas_hoy_usd = 0.0
        perdidas_consecutivas = 0
        capital_inicial_dia = saldo
        ts_inicio_dia = str(hoy)
        print(f"[NEW DAY] Starting capital: ${saldo:.2f}")

def obtener_saldo_usdc():
    try:
        balance = exchange.fetch_balance()
        return float(balance.get('USDC', {}).get('free', 0.0))
    except Exception as e:
        print(f"[ERROR] Balance: {e}")
        return 0.0

def detectar_posiciones_existentes():
    """Detects real open positions in the account on startup."""
    print("[STARTUP] Looking for open positions in account...")
    try:
        balance = exchange.fetch_balance()
        for simbolo in SIMBOLOS_ESCANEAR:
            if simbolo in posiciones_activas:
                continue
            activo = simbolo.split('/')[0]
            libre = float(balance.get(activo, {}).get('free', 0.0))
            precio_actual = obtener_precio(simbolo)
            if precio_actual is None:
                continue
            valor_usd = libre * precio_actual
            # If value exceeds $1, consider it an open position
            if valor_usd > 1.0:
                sl = precio_actual * (1 - STOP_LOSS_PCT)
                tp = precio_actual * (1 + TAKE_PROFIT_PCT)
                posiciones_activas[simbolo] = {
                    'cantidad': libre,
                    'precio_entrada': precio_actual,  # estimated price (current)
                    'pico': precio_actual,
                    'ts_entrada': time.time(),
                    'sl': sl,
                    'tp': tp,
                    'trailing_activo': False,
                }
                print(f"[RECOVERED] {simbolo}: {libre:.6f} {activo} (${valor_usd:.2f}) | SL ${sl:.4f} | TP ${tp:.4f}")
    except Exception as e:
        print(f"[ERROR] detect_existing_positions: {e}")

def obtener_precio(simbolo):
    try:
        ticker = exchange.fetch_ticker(simbolo)
        return float(ticker['last'])
    except Exception as e:
        print(f"[ERROR] Price {simbolo}: {e}")
        return None

def obtener_velas(simbolo):
    try:
        ohlcv = exchange.fetch_ohlcv(simbolo, TIMEFRAME, limit=VELAS_HIST)
        df = pd.DataFrame(ohlcv, columns=['ts', 'open', 'high', 'low', 'close', 'volume'])
        df['close'] = df['close'].astype(float)
        df['volume'] = df['volume'].astype(float)
        return df
    except Exception as e:
        print(f"[ERROR] Candles {simbolo}: {e}")
        return None

def analizar(simbolo):
    """Analyzes whether there is an entry signal for the symbol."""
    df = obtener_velas(simbolo)
    if df is None or len(df) < VELAS_LENTA_MIN():
        return None

    close = df['close']
    df['sma_r'] = ta.sma(close, length=SMA_RAPIDA)
    df['sma_l'] = ta.sma(close, length=SMA_LENTA)
    adx_df = ta.adx(df['high'], df['low'], close, length=14)
    df['adx'] = adx_df.iloc[:, 0] if adx_df is not None else 0
    df['rsi'] = ta.rsi(close, length=14)
    df['roc'] = close.pct_change(3) * 100

    ult = df.iloc[-1]
    sma_r  = ult['sma_r']
    sma_l  = ult['sma_l']
    adx    = ult['adx']
    rsi    = ult['rsi']
    roc    = ult['roc']
    precio = ult['close']

    if any(pd.isna(v) for v in [sma_r, sma_l, adx, rsi, roc]):
        return None

    elegible = (
        sma_r > sma_l and
        rsi > RSI_ENTRADA and
        adx > ADX_ENTRADA and
        roc > 0
    )

    # Score (0-100) to compare between symbols
    score = 0
    if sma_r > sma_l:     score += 30
    if rsi > RSI_ENTRADA: score += 20
    if adx > ADX_ENTRADA: score += 20
    if roc > 0:           score += 15
    if roc > 0.5:         score += 10
    if adx > 25:          score += 5

    return {
        'simbolo': simbolo,
        'precio': precio,
        'sma_r': sma_r,
        'sma_l': sma_l,
        'adx': adx,
        'rsi': rsi,
        'roc': roc,
        'elegible': elegible,
        'score': score
    }

def VELAS_LENTA_MIN():
    return SMA_LENTA + 15

def ejecutar_compra(simbolo, precio):
    global ops_hoy, MODO_SIMULACION
    try:
        cantidad_usdc = CAPITAL_POR_POSICION
        info_mercado = exchange.market(simbolo)
        cantidad_base = cantidad_usdc / precio
        cantidad_base = exchange.amount_to_precision(simbolo, cantidad_base)

        print(f"\n[BUY] {simbolo} @ ${precio:.4f} | {cantidad_usdc:.2f} USDC")

        if not MODO_SIMULACION:
            orden = exchange.create_market_buy_order(simbolo, float(cantidad_base))
            cantidad_real = float(orden.get('filled', cantidad_base))
            precio_real = float(orden.get('average', precio)) if orden.get('average') else precio
        else:
            cantidad_real = float(cantidad_base)
            precio_real = precio

        sl = precio_real * (1 - STOP_LOSS_PCT)
        tp = precio_real * (1 + TAKE_PROFIT_PCT)

        posiciones_activas[simbolo] = {
            'cantidad': cantidad_real,
            'precio_entrada': precio_real,
            'pico': precio_real,
            'sl': sl,
            'tp': tp,
            'trailing_activo': False,
            'ts_entrada': time.time(),
        }
        ops_hoy += 1
        registrar_csv(simbolo, 'BUY', precio_real, cantidad_real, 0.0)
        print(f"[OK] Position opened | SL: ${sl:.4f} | TP: ${tp:.4f}")
        return True

    except Exception as e:
        print(f"[ERROR] Buy {simbolo}: {e}")
        return False

def ejecutar_venta(simbolo, precio, motivo):
    global perdidas_hoy_usd, perdidas_consecutivas, en_pausa, ts_fin_pausa
    pos = posiciones_activas.get(simbolo)
    if not pos:
        return

    pnl_pct = (precio - pos['precio_entrada']) / pos['precio_entrada'] * 100
    pnl_usd = (precio - pos['precio_entrada']) * pos['cantidad']

    print(f"\n[SELL] {simbolo} @ ${precio:.4f} | PnL: {pnl_pct:+.2f}% ({pnl_usd:+.2f} USD) | {motivo}")

    if not MODO_SIMULACION:
        try:
            # Fetch actual asset balance instead of using stored quantity
            activo = simbolo.split('/')[0]
            balance = exchange.fetch_balance()
            cantidad_real = float(balance.get(activo, {}).get('free', 0.0))
            if cantidad_real <= 0:
                print(f"[WARNING] No {activo} balance to sell. Cleaning up position.")
                cooldowns[simbolo] = time.time() + COOLDOWN_SIMBOLO_SEG
                del posiciones_activas[simbolo]
                return
            cantidad_venta = exchange.amount_to_precision(simbolo, cantidad_real)
            exchange.create_market_sell_order(simbolo, float(cantidad_venta))
        except Exception as e:
            print(f"[ERROR] Sell {simbolo}: {e}")
            return

    registrar_csv(simbolo, 'SELL', precio, pos['cantidad'], pnl_usd)

    if pnl_usd < 0:
        perdidas_hoy_usd += abs(pnl_usd)
        perdidas_consecutivas += 1
        if perdidas_consecutivas >= PAUSA_RACHA_PERDIDAS:
            en_pausa = True
            ts_fin_pausa = time.time() + PAUSA_DURACION_SEG
            print(f"[PAUSE] {PAUSA_RACHA_PERDIDAS} consecutive losses. Pausing for {PAUSA_DURACION_SEG//60} min.")
    else:
        perdidas_consecutivas = 0

    cooldowns[simbolo] = time.time() + COOLDOWN_SIMBOLO_SEG
    del posiciones_activas[simbolo]

def gestionar_salidas():
    """Reviews all open positions and sells if conditions are met."""
    ahora = time.time()
    for simbolo in list(posiciones_activas.keys()):
        pos = posiciones_activas[simbolo]
        precio = obtener_precio(simbolo)
        if precio is None:
            continue

        # Update peak
        if precio > pos['pico']:
            posiciones_activas[simbolo]['pico'] = precio

        pico = posiciones_activas[simbolo]['pico']
        pnl_pct = (precio - pos['precio_entrada']) / pos['precio_entrada']

        # Activate trailing
        if not pos['trailing_activo'] and pnl_pct >= TRAILING_TRIGGER:
            posiciones_activas[simbolo]['trailing_activo'] = True
            print(f"[TRAILING] {simbolo} activated @ ${precio:.4f}")

        # Regular stop-loss
        if precio <= pos['sl']:
            ejecutar_venta(simbolo, precio, 'STOP-LOSS')
            continue

        # Take-profit
        if precio >= pos['tp']:
            ejecutar_venta(simbolo, precio, 'TAKE-PROFIT')
            continue

        # Trailing stop
        if pos['trailing_activo']:
            stop_trailing = pico * (1 - TRAILING_OFFSET)
            if precio <= stop_trailing:
                ejecutar_venta(simbolo, precio, 'TRAILING-STOP')
                continue

        # Maximum hold time
        horas_en_posicion = (ahora - pos['ts_entrada']) / 3600
        if horas_en_posicion >= MAX_HOLD_HORAS:
            ejecutar_venta(simbolo, precio, f'MAX-TIME ({horas_en_posicion:.1f}h)')
            continue

def puede_abrir_nueva(simbolo):
    """Checks whether a new position can be opened for this symbol."""
    global en_pausa, ts_fin_pausa
    ahora = time.time()

    if en_pausa:
        if ahora >= ts_fin_pausa:
            en_pausa = False
            print("[INFO] Pause over, resuming operations.")
        else:
            return False, "Paused due to losing streak"

    if simbolo in posiciones_activas:
        return False, "Position already open"

    if len(posiciones_activas) >= MAX_POSICIONES:
        return False, f"Max positions ({MAX_POSICIONES}) reached"

    if ops_hoy >= MAX_OPS_DIA:
        return False, f"Daily limit ({MAX_OPS_DIA} ops)"

    if simbolo in cooldowns and ahora < cooldowns[simbolo]:
        mins = (cooldowns[simbolo] - ahora) / 60
        return False, f"Cooldown {mins:.0f} min"

    saldo = obtener_saldo_usdc()
    if saldo < CAPITAL_POR_POSICION:
        return False, f"Insufficient balance (${saldo:.2f})"

    # Daily loss limit
    if capital_inicial_dia > 0:
        perdida_pct = perdidas_hoy_usd / capital_inicial_dia
        if perdida_pct >= MAX_PERDIDA_DIA_PCT:
            return False, f"Daily loss limit ({perdida_pct*100:.1f}%)"

    return True, "OK"

def registrar_csv(simbolo, accion, precio, cantidad, pnl):
    existe = os.path.exists(CSV_LOG)
    with open(CSV_LOG, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        if not existe:
            writer.writerow(['date', 'symbol', 'action', 'price', 'quantity', 'pnl_usd'])
        writer.writerow([
            datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            simbolo, accion, f"{precio:.6f}", f"{cantidad:.6f}", f"{pnl:.4f}"
        ])

def guardar_estado():
    try:
        estado = {
            'ts': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'posiciones': len(posiciones_activas),
            'ops_hoy': ops_hoy,
            'perdidas_hoy_usd': round(perdidas_hoy_usd, 4),
            'en_pausa': en_pausa,
            'simbolos_activos': list(posiciones_activas.keys()),
            'detalles': {
                s: {
                    'precio_entrada': round(p['precio_entrada'], 6),
                    'pnl_pct': round((obtener_precio(s) or p['precio_entrada'] - p['precio_entrada']) / p['precio_entrada'] * 100, 2)
                }
                for s, p in posiciones_activas.items()
            }
        }
        with open(ESTADO_FILE, 'w') as f:
            json.dump(estado, f, indent=2)
    except Exception:
        pass

def imprimir_estado(resultados_scan):
    print("\n" + "="*55)
    print(f"  MULTI-SYMBOL BOT | {datetime.now().strftime('%H:%M:%S')} | {'LIVE' if not MODO_SIMULACION else 'SIM'}")
    print("="*55)
    saldo = obtener_saldo_usdc()
    print(f"  💰 USDC free:       ${saldo:.2f}")
    print(f"  📊 Positions:       {len(posiciones_activas)}/{MAX_POSICIONES}")
    print(f"  📅 Ops today:       {ops_hoy}/{MAX_OPS_DIA}")
    print(f"  📉 Daily losses:    ${perdidas_hoy_usd:.2f}")
    print(f"  ⏸️  Paused:          {'YES' if en_pausa else 'NO'}")
    if posiciones_activas:
        print(f"\n  --- OPEN POSITIONS ---")
        for s, p in posiciones_activas.items():
            precio_act = obtener_precio(s)
            if precio_act:
                pnl = (precio_act - p['precio_entrada']) / p['precio_entrada'] * 100
                print(f"  {s:12s} entry ${p['precio_entrada']:.4f} | current ${precio_act:.4f} | PnL {pnl:+.2f}%")
    if resultados_scan:
        print(f"\n  --- MARKET SCAN (top signals) ---")
        for r in resultados_scan[:5]:
            status = "✅ ELIGIBLE" if r['elegible'] else "⏳ SETUP"
            print(f"  {r['simbolo']:12s} Score:{r['score']:3d} ADX:{r['adx']:.1f} RSI:{r['rsi']:.1f} ROC:{r['roc']:+.2f}% {status}")
    print("="*55)

# ============================================================
# MAIN LOOP
# ============================================================
def main():
    print("="*55)
    print("  MULTI-SYMBOL BOT STARTING...")
    print(f"  Pairs:     {', '.join(SIMBOLOS_ESCANEAR)}")
    print(f"  Capital/trade: ${CAPITAL_POR_POSICION} | Max pos: {MAX_POSICIONES}")
    print(f"  SL: {STOP_LOSS_PCT*100:.1f}% | TP: {TAKE_PROFIT_PCT*100:.1f}%")
    print(f"  Mode: {'SIMULATION' if MODO_SIMULACION else '*** LIVE ***'}")
    print("="*55)

    # Load markets once
    exchange.load_markets()

    # Detect open positions before starting the loop
    if not MODO_SIMULACION:
        detectar_posiciones_existentes()

    ciclo = 0
    while True:
        ciclo += 1
        try:
            # Sync day
            saldo = obtener_saldo_usdc()
            inicializar_dia(saldo)

            # 1. Manage exits for open positions
            if posiciones_activas:
                gestionar_salidas()

            # 2. Scan market for new entries
            resultados = []
            for simbolo in SIMBOLOS_ESCANEAR:
                if simbolo in posiciones_activas:
                    continue  # Already have a position, skip analysis
                analisis = analizar(simbolo)
                if analisis:
                    resultados.append(analisis)

            # Sort by score descending
            resultados.sort(key=lambda x: x['score'], reverse=True)

            # 3. Enter best eligible signals
            for r in resultados:
                if not r['elegible']:
                    continue
                simbolo = r['simbolo']
                puede, motivo = puede_abrir_nueva(simbolo)
                if puede:
                    ejecutar_compra(simbolo, r['precio'])
                    time.sleep(1)
                else:
                    if motivo not in ["Position already open", f"Max positions ({MAX_POSICIONES}) reached"]:
                        print(f"[BLOCKED] {simbolo}: {motivo}")

            # 4. Print status every 5 cycles
            if ciclo % 5 == 0 or ciclo == 1:
                imprimir_estado(resultados)

            # 5. Save JSON state
            guardar_estado()

            # Wait before next cycle (60s to avoid API rate limits)
            print(f"[Cycle {ciclo}] Waiting 60s... | Positions: {list(posiciones_activas.keys()) or 'None'}")
            time.sleep(60)

        except KeyboardInterrupt:
            print("\n[STOP] Bot stopped by user.")
            # Close open positions if any
            if posiciones_activas:
                print(f"[INFO] You have {len(posiciones_activas)} open positions: {list(posiciones_activas.keys())}")
                print("[INFO] Close them manually on Binance if needed.")
            break
        except Exception as e:
            print(f"[GENERAL ERROR] Cycle {ciclo}: {e}")
            time.sleep(30)

if __name__ == '__main__':
    main()
