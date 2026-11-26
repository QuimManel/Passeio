"""Gera index.html a partir do registo GPS (phyphox, Samsung Galaxy A56) de 26-11-2026.
Uso: python3 gerar.py dados/localizacao_gps_2026-11-26.csv
Autor: Joaquim Paulino (Quim Manel) — Mestrado em Educação em Informática
"""
import sys, json, math
import numpy as np
import pandas as pd

FICH = sys.argv[1] if len(sys.argv) > 1 else "dados/localizacao_gps_2026-11-26.csv"
d = pd.read_csv(FICH) if FICH.endswith(".csv") else pd.read_excel(FICH, sheet_name="Raw Data")
d.columns = ["t", "lat", "lon", "alt", "altw", "v", "dir", "dist", "hacc", "vacc", "sat"]
d["v"] = d.v.fillna(0)

# nomes das paragens (pela ordem em que acontecem)
NOMES_PARAGENS = ["pagar propinas", "comprar pão"]

# ---------- paragens: velocidade (média de 5 s) abaixo de 0,3 m/s durante 10 s ou mais ----------
vs = d.v.rolling(5, center=True, min_periods=1).mean()
parado = vs < 0.3
blocos = (parado != parado.shift()).cumsum()
paragens = []
for _, g in d[parado].groupby(blocos[parado]):
    if g.t.iloc[-1] - g.t.iloc[0] >= 10:
        paragens.append(dict(i0=int(g.index[0]), i1=int(g.index[-1]), t0=float(g.t.iloc[0]),
                             dur=float(g.t.iloc[-1] - g.t.iloc[0]), lat=float(g.lat.median()), lon=float(g.lon.median())))
mov = np.ones(len(d), bool)
for pg in paragens:
    mov[pg["i0"]:pg["i1"] + 1] = False
for k, pg in enumerate(paragens):
    pg["nome"] = NOMES_PARAGENS[k] if k < len(NOMES_PARAGENS) else f"paragem {k+1}"

# ---------- distância (só a andar: o ruído do GPS parado não conta) ----------
R = 6371008.8
lat0 = math.radians(d.lat.mean())
x = (np.radians(d.lon - d.lon.mean()) * math.cos(lat0) * R).values   # metros (este)
y = (np.radians(d.lat - d.lat.mean()) * R).values                     # metros (norte)
seg = np.hypot(np.diff(x), np.diff(y))
seg[~(mov[:-1] & mov[1:])] = 0
s = np.concatenate([[0], np.cumsum(seg)])
d["s"] = s
d["kmh"] = d.v * 3.6
d["kmh_s"] = d.kmh.rolling(5, center=True, min_periods=1).mean()
for pg in paragens:
    pg["s"] = float(s[pg["i0"]])
dur = d.t.iloc[-1] - d.t.iloc[0]
t_parado = sum(pg["dur"] for pg in paragens)
t_mov = dur - t_parado
dist = s[-1]

dm = d[mov].copy()                                   # só os pontos em movimento
vmed_coord = dist / t_mov * 3.6
vmed = float(dm.kmh.mean())                          # média do sensor, a andar

# altitude suavizada (média móvel 15 pontos, só a andar) e declive em janelas de 20 m
dm["alt_s"] = dm.alt.rolling(15, center=True, min_periods=1).mean()
su, iu = np.unique(dm.s.values, return_index=True)
alt_i = np.interp(np.arange(0, dist, 1.0), su, dm.alt_s.values[iu])
def declive_em(si):
    a, b = max(si - 10, 0), min(si + 10, dist - 1)
    return (np.interp(b, np.arange(len(alt_i)), alt_i) - np.interp(a, np.arange(len(alt_i)), alt_i)) / (b - a) * 100
dm["decl"] = [declive_em(v) for v in dm.s]

def terreno(p):
    return "subida" if p > 1.5 else ("descida" if p < -1.5 else "plano")
dm["terreno"] = dm.decl.apply(terreno)
por_terreno = dm.groupby("terreno").agg(kmh=("kmh", "mean"), n=("kmh", "size"))
corr = float(np.corrcoef(dm.decl, dm.kmh_s)[0, 1])

# parciais de 50 m
parciais = []
for i in range(0, int(dist // 50)):   # só blocos completos de 50 m
    a, b = i * 50, min((i + 1) * 50, dist)
    tmov = np.cumsum(np.concatenate([[0], np.diff(d.t) * (mov[:-1] & mov[1:])]))
    ta, tb = np.interp([a, b], su, tmov[mov][iu])
    m = (dm.s >= a) & (dm.s <= b)
    parciais.append(dict(a=a, b=b, seg=tb - ta, kmh=(b - a) / (tb - ta) * 3.6,
                         decl=float(dm.decl[m].mean())))

desnivel_sub = float(np.clip(np.diff(dm.alt_s), 0, None).sum())
desnivel_desc = float(-np.clip(np.diff(dm.alt_s), None, 0).sum())

# ---------- paleta (sem azul) ----------
CLASSES = [(0, 3, "#3d1c32", "&lt; 3"), (3, 4.5, "#7a2048", "3 – 4,5"),
           (4.5, 5.5, "#c0392b", "4,5 – 5,5"), (5.5, 6.5, "#e67e22", "5,5 – 6,5"),
           (6.5, 99, "#f1c40f", "≥ 6,5")]
def cor(k):
    for lo, hi, c, _ in CLASSES:
        if lo <= k < hi:
            return c
    return CLASSES[-1][2]
TERR = {"subida": "#8e2c2c", "plano": "#8a8a8a", "descida": "#d68a3a"}

def f(v, n=1):
    return f"{v:,.{n}f}".replace(",", " ").replace(".", ",")

# ---------- SVG 1: traçado ----------
# durante as paragens o GPS "dança" à volta do mesmo sítio: desenha-se só o ponto mediano
xd, yd = x.copy(), y.copy()
for pg in paragens:
    sl = slice(pg["i0"], pg["i1"] + 1)
    xd[sl], yd[sl] = np.median(x[sl]), np.median(y[sl])
W, H, P = 560, 560, 40
sc = min((W - 2 * P) / (xd.max() - xd.min()), (H - 2 * P) / (yd.max() - yd.min()))
X = P + (xd - xd.min()) * sc + ((W - 2 * P) - (xd.max() - xd.min()) * sc) / 2
Y = H - P - (yd - yd.min()) * sc - ((H - 2 * P) - (yd.max() - yd.min()) * sc) / 2
linhas = []
linhas.append('<polyline fill="none" stroke="#1a1a1a" stroke-width="9" stroke-linecap="round" stroke-linejoin="round" points="'
              + " ".join(f"{a:.1f},{b:.1f}" for a, b in zip(X, Y)) + '"/>')
for i in range(len(X) - 1):
    if mov[i] and mov[i + 1]:
        linhas.append(f'<line x1="{X[i]:.1f}" y1="{Y[i]:.1f}" x2="{X[i+1]:.1f}" y2="{Y[i+1]:.1f}" '
                      f'stroke="{cor(d.kmh_s[i])}" stroke-width="6" stroke-linecap="round"/>')
# marcos de 100 m
for m in range(100, int(dist), 100):
    k = np.searchsorted(s, m)
    linhas.append(f'<circle cx="{X[k]:.1f}" cy="{Y[k]:.1f}" r="9" fill="#fff" stroke="#1a1a1a" stroke-width="1.5"/>'
                  f'<text x="{X[k]:.1f}" y="{Y[k]+3.5:.1f}" text-anchor="middle" font-size="9" font-weight="700">{m}</text>')
# paragens
for k, pg in enumerate(paragens):
    i = pg["i0"]
    linhas.append(f'<rect x="{X[i]-11:.1f}" y="{Y[i]-11:.1f}" width="22" height="22" rx="4" fill="#1a1a1a"/>'
                  f'<text x="{X[i]:.1f}" y="{Y[i]+4.5:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#fff">P{k+1}</text>')
fim_longe = math.hypot(X[-1] - X[0], Y[-1] - Y[0]) / sc > 20
linhas.append(f'<circle cx="{X[0]:.1f}" cy="{Y[0]:.1f}" r="7" fill="#1a1a1a"/>'
              f'<text x="{X[0]:.1f}" y="{Y[0]-14:.1f}" text-anchor="middle" font-size="12" font-weight="700">{"Partida" if fim_longe else "Partida / chegada"}</text>')
if fim_longe:
    linhas.append(f'<circle cx="{X[-1]:.1f}" cy="{Y[-1]:.1f}" r="7" fill="#fff" stroke="#1a1a1a" stroke-width="3"/>'
                  f'<text x="{X[-1]:.1f}" y="{Y[-1]+22:.1f}" text-anchor="middle" font-size="12" font-weight="700">Chegada</text>')
# barra de escala 50 m e norte
linhas.append(f'<line x1="{P}" y1="{H-12}" x2="{P+50*sc:.1f}" y2="{H-12}" stroke="#1a1a1a" stroke-width="3"/>'
              f'<text x="{P}" y="{H-18}" font-size="11">50 m</text>'
              f'<text x="{W-P}" y="{P}" text-anchor="end" font-size="14" font-weight="700">N ↑</text>')
svg_mapa = f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Traçado do passeio colorido por velocidade">{"".join(linhas)}</svg>'

# ---------- SVG 2: relevo + velocidade (só a andar) ----------
W2, H2, L, Rm, T, B = 900, 380, 55, 55, 20, 40
def px(sv): return L + sv / dist * (W2 - L - Rm)
amin, amax = math.floor(dm.alt_s.min()), math.ceil(dm.alt_s.max())
def pa(a): return T + (amax - a) / (amax - amin) * (H2 - T - B)
vmax = 9
def pv(v): return T + (vmax - v) / vmax * (H2 - T - B)
g = []
ms_, ter_, alt_, kmh_ = dm.s.values, dm.terreno.values, dm.alt_s.values, dm.kmh_s.values
for i in range(len(ms_) - 1):
    g.append(f'<rect x="{px(ms_[i]):.1f}" y="{H2-B}" width="{max(px(ms_[i+1])-px(ms_[i]),0)+0.4:.1f}" height="8" fill="{TERR[ter_[i]]}"/>')
pts = " ".join(f"{px(a):.1f},{pa(b):.1f}" for a, b in zip(ms_, alt_))
g.append(f'<polygon points="{px(0):.1f},{H2-B} {pts} {px(dist):.1f},{H2-B}" fill="#e9e4df" stroke="#9c9088" stroke-width="1"/>')
for v in range(0, vmax + 1, 3):
    g.append(f'<line x1="{L}" x2="{W2-Rm}" y1="{pv(v):.1f}" y2="{pv(v):.1f}" stroke="#ddd" stroke-dasharray="3 3"/>'
             f'<text x="{W2-Rm+6}" y="{pv(v)+4:.1f}" font-size="11">{v}</text>')
passo = 2 if amax - amin <= 14 else 5
for a in range(amin - amin % passo, amax + 1, passo):
    if a >= amin:
        g.append(f'<text x="{L-6}" y="{pa(a)+4:.1f}" font-size="11" text-anchor="end" fill="#6b625c">{a}</text>')
for m in range(0, int(dist) + 1, 100):
    g.append(f'<text x="{px(m):.1f}" y="{H2-12}" font-size="11" text-anchor="middle">{m} m</text>')
g.append(f'<text x="4" y="{T-6}" font-size="11" fill="#6b625c">altitude (m)</text>'
         f'<text x="{W2-Rm+6}" y="{T-6}" font-size="11">km/h</text>')
seq = dm.index.values
for i in range(len(ms_) - 1):
    if seq[i + 1] == seq[i] + 1:
        g.append(f'<line x1="{px(ms_[i]):.1f}" y1="{pv(kmh_[i]):.1f}" x2="{px(ms_[i+1]):.1f}" y2="{pv(kmh_[i+1]):.1f}" '
                 f'stroke="{cor(kmh_[i])}" stroke-width="3" stroke-linecap="round"/>')
for k, pg in enumerate(paragens):
    g.append(f'<line x1="{px(pg["s"]):.1f}" x2="{px(pg["s"]):.1f}" y1="{T}" y2="{H2-B}" stroke="#1a1a1a" stroke-width="1.5"/>'
             f'<rect x="{px(pg["s"])-13:.1f}" y="{T}" width="26" height="18" rx="3" fill="#1a1a1a"/>'
             f'<text x="{px(pg["s"]):.1f}" y="{T+13}" text-anchor="middle" font-size="11" font-weight="700" fill="#fff">P{k+1}</text>')
g.append(f'<line x1="{L}" x2="{W2-Rm}" y1="{pv(vmed):.1f}" y2="{pv(vmed):.1f}" stroke="#1a1a1a" stroke-width="1.2" stroke-dasharray="6 4"/>'
         f'<text x="{L+6}" y="{pv(vmed)-6:.1f}" font-size="11" font-weight="700">média a andar {f(vmed,2)} km/h</text>')
svg_perfil = f'<svg viewBox="0 0 {W2} {H2}" role="img" aria-label="Altitude e velocidade ao longo da distância">{"".join(g)}</svg>'

# ---------- SVG 4: linha do tempo (a andar / parado) ----------
W4, H4, L4 = 900, 110, 10
def pt(tt): return L4 + tt / dur * (W4 - 2 * L4)
tl = [f'<rect x="{pt(0):.1f}" y="30" width="{pt(dur)-pt(0):.1f}" height="30" fill="#e67e22"/>']
for k, pg in enumerate(paragens):
    tl.append(f'<rect x="{pt(pg["t0"]):.1f}" y="30" width="{pt(pg["t0"]+pg["dur"])-pt(pg["t0"]):.1f}" height="30" fill="#3d1c32"/>'
              f'<text x="{pt(pg["t0"]+pg["dur"]/2):.1f}" y="22" text-anchor="middle" font-size="12" font-weight="700">P{k+1} · {pg["nome"]} · {f(pg["dur"],0)} s</text>')
for mm in range(0, int(dur // 60) + 1):
    tl.append(f'<text x="{pt(mm*60):.1f}" y="80" text-anchor="{"start" if mm == 0 else "middle"}" font-size="11">{mm} min</text>')
svg_tempo = f'<svg viewBox="0 0 {W4} {H4}" role="img" aria-label="Linha do tempo: a andar e parado">{"".join(tl)}</svg>'

# ---------- SVG 3: parciais 50 m ----------
W3, H3, L3, B3 = 900, 260, 40, 50
bw = (W3 - L3 - 10) / len(parciais)
mx = max(p["kmh"] for p in parciais) * 1.15
b = []
for i, p in enumerate(parciais):
    h = p["kmh"] / mx * (H3 - B3 - 20)
    xx = L3 + i * bw + 4
    b.append(f'<rect x="{xx:.1f}" y="{H3-B3-h:.1f}" width="{bw-8:.1f}" height="{h:.1f}" fill="{cor(p["kmh"])}" rx="3"/>'
             f'<text x="{xx+(bw-8)/2:.1f}" y="{H3-B3-h-6:.1f}" text-anchor="middle" font-size="12" font-weight="700">{f(p["kmh"],1)}</text>'
             f'<text x="{xx+(bw-8)/2:.1f}" y="{H3-B3+16:.1f}" text-anchor="middle" font-size="10">{int(p["a"])}–{int(p["b"])} m</text>'
             f'<text x="{xx+(bw-8)/2:.1f}" y="{H3-B3+30:.1f}" text-anchor="middle" font-size="10" fill="#6b625c">{"+" if p["decl"]>0 else ""}{f(p["decl"],1)} %</text>')
b.append(f'<line x1="{L3}" x2="{W3-10}" y1="{H3-B3}" y2="{H3-B3}" stroke="#1a1a1a"/>')
svg_parc = f'<svg viewBox="0 0 {W3} {H3}" role="img" aria-label="Velocidade média em cada parcial de 50 metros">{"".join(b)}</svg>'

# ---------- dados para mapa Leaflet ----------
geo = [[round(a, 6), round(o, 6), round(k, 2), int(mv)] for a, o, k, mv in zip(d.lat, d.lon, d.kmh_s, mov)]
paragens_js = json.dumps([[pg["lat"], pg["lon"], f"P{k+1} · {pg['nome']} · {f(pg['dur'],0)} s"] for k, pg in enumerate(paragens)], ensure_ascii=False)
cores_js = json.dumps([[lo, c] for lo, hi, c, _ in CLASSES])

leg = "".join(f'<span><i style="background:{c}"></i>{t} km/h</span>' for _, _, c, t in CLASSES)
mais_lenta = min(parciais, key=lambda p: p["kmh"])
mais_rapida = max(parciais, key=lambda p: p["kmh"])
kt = {k: por_terreno.kmh.get(k, float("nan")) for k in ["subida", "plano", "descida"]}
nt = {k: int(por_terreno.n.get(k, 0)) for k in ["subida", "plano", "descida"]}

html = f"""<!DOCTYPE html>
<html lang="pt-PT">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Passeio em Ribamar, pagar propinas e comprar pão</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<style>
:root {{ --tinta:#1a1a1a; --cinza:#6b625c; --papel:#faf7f2; --linha:#e3ddd5; --acento:#c0392b; }}
* {{ box-sizing:border-box }}
body {{ margin:0; background:var(--papel); color:var(--tinta);
  font-family: Georgia, "Times New Roman", serif; line-height:1.55 }}
header, main, footer {{ max-width:980px; margin:0 auto; padding:0 20px }}
header {{ padding-top:36px; border-bottom:3px solid var(--tinta) }}
.kicker {{ font:700 12px/1 system-ui, sans-serif; letter-spacing:.14em; text-transform:uppercase; color:var(--acento) }}
h1 {{ font-size:clamp(30px,5vw,48px); margin:.3em 0 .1em; line-height:1.1 }}
.sub {{ font-size:19px; color:var(--cinza); margin:0 0 22px }}
h2 {{ font-size:24px; margin:44px 0 6px; border-left:6px solid var(--acento); padding-left:12px }}
p.nota {{ color:var(--cinza); font-size:15px; margin-top:4px }}
.numeros {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(130px,1fr)); gap:12px; margin:26px 0 }}
.numeros div {{ background:#fff; border:1px solid var(--linha); border-top:4px solid var(--tinta); padding:12px 14px }}
.numeros b {{ display:block; font:700 26px/1.1 system-ui, sans-serif }}
.numeros span {{ font:13px system-ui, sans-serif; color:var(--cinza) }}
.cartao {{ background:#fff; border:1px solid var(--linha); padding:16px; margin-top:12px }}
.duas {{ display:grid; grid-template-columns:1fr 1fr; gap:16px }}
@media (max-width:760px) {{ .duas {{ grid-template-columns:1fr }} }}
svg {{ width:100%; height:auto; font-family:system-ui, sans-serif; display:block }}
#mapa {{ height:520px; border:1px solid var(--linha) }}
#mapa .leaflet-tile-pane {{ filter: grayscale(1) contrast(.9) brightness(1.05) }}
.legenda {{ display:flex; flex-wrap:wrap; gap:14px; font:13px system-ui, sans-serif; margin:10px 0 0 }}
.legenda i {{ display:inline-block; width:22px; height:10px; margin-right:6px; vertical-align:middle; border:1px solid #0003 }}
table {{ width:100%; border-collapse:collapse; font:15px system-ui, sans-serif }}
th, td {{ padding:8px 10px; text-align:left; border-bottom:1px solid var(--linha) }}
th {{ background:var(--tinta); color:#fff }}
tbody tr:nth-child(even) {{ background:#f4f0ea }}
.destaque {{ background:#fff; border-left:6px solid var(--acento); padding:14px 18px; font-size:18px; margin:18px 0 }}
footer {{ margin-top:50px; padding:24px 20px 40px; border-top:1px solid var(--linha); font:13px system-ui, sans-serif; color:var(--cinza) }}
a {{ color:var(--acento) }}
</style>
</head>
<body>
<header>
  <div class="kicker">Caderno de campo · Ribamar · 26 nov 2026</div>
  <h1>Passeio em Ribamar, pagar propinas e comprar pão</h1>
  <p class="sub">Será que o relevo explica o ritmo de um passeio a pé — tirando as paragens?</p>
</header>
<main>
<section class="numeros">
  <div><b>{f(dist,0)} m</b><span>distância a andar (calculada das coordenadas)</span></div>
  <div><b>{int(dur//60)} min {f(dur%60,0)} s</b><span>duração total</span></div>
  <div><b>{int(t_mov//60)} min {f(t_mov%60,0)} s</b><span>tempo a andar</span></div>
  <div><b>{len(paragens)}</b><span>paragens ({int(t_parado//60)} min {f(t_parado%60,0)} s parado)</span></div>
  <div><b>{f(vmed,2)} km/h</b><span>velocidade média a andar (sensor)</span></div>
  <div><b>{f(dm.alt_s.max()-dm.alt_s.min(),1)} m</b><span>entre o ponto mais alto e o mais baixo</span></div>
</section>

<div class="destaque">A andar, nas <b>subidas</b> fui em média a <b>{f(kt['subida'],2)} km/h</b>, no <b>plano</b> a <b>{f(kt['plano'],2)} km/h</b>
e nas <b>descidas</b> a <b>{f(kt['descida'],2)} km/h</b>. A correlação entre declive e velocidade é <b>r = {f(corr,2)}</b>.
As {len(paragens)} paragens ocuparam <b>{f(t_parado/dur*100,0)} %</b> do tempo do passeio.</div>

<h2>1. O traçado</h2>
<p class="nota">Cada troço está colorido pela velocidade (média móvel de 5 s). Os círculos brancos marcam cada 100 m; os quadrados pretos (P1, P2) são as paragens.</p>
<div class="duas">
  <div class="cartao">{svg_mapa}</div>
  <div class="cartao"><div id="mapa" aria-label="Mapa interativo"></div></div>
</div>
<div class="legenda">{leg}</div>

<h2>2. Relevo e velocidade lado a lado</h2>
<p class="nota">Área cinzenta: altitude (escala à esquerda). Linha colorida: velocidade a andar (escala à direita). As paragens (P1, P2) estão marcadas e o tempo parado não entra.
Faixa inferior: terreno — <span style="color:{TERR['subida']}">■ subida</span> (declive &gt; 1,5 %),
<span style="color:{TERR['plano']}">■ plano</span>, <span style="color:{TERR['descida']}">■ descida</span> (&lt; −1,5 %).</p>
<div class="cartao">{svg_perfil}</div>

<h2>3. Parciais de 50 metros</h2>
<p class="nota">Velocidade média em cada bloco de 50 m (distância das coordenadas ÷ tempo a andar, sem contar as paragens) e, por baixo, o declive médio desse bloco.
O mais lento foi {int(mais_lenta['a'])}–{int(mais_lenta['b'])} m ({f(mais_lenta['kmh'],1)} km/h);
o mais rápido foi {int(mais_rapida['a'])}–{int(mais_rapida['b'])} m ({f(mais_rapida['kmh'],1)} km/h).</p>
<div class="cartao">{svg_parc}</div>

<h2>4. Resumo por tipo de terreno (só a andar)</h2>
<div class="cartao">
<table>
<thead><tr><th>Terreno</th><th>Pontos GPS</th><th>Velocidade média</th></tr></thead>
<tbody>
<tr><td>Subida</td><td>{nt['subida']}</td><td>{f(kt['subida'],2)} km/h</td></tr>
<tr><td>Plano</td><td>{nt['plano']}</td><td>{f(kt['plano'],2)} km/h</td></tr>
<tr><td>Descida</td><td>{nt['descida']}</td><td>{f(kt['descida'],2)} km/h</td></tr>
</tbody></table>
<p class="nota">Desnível acumulado: +{f(desnivel_sub,1)} m a subir e −{f(desnivel_desc,1)} m a descer (altitude suavizada).</p>
</div>

<h2>5. As paragens</h2>
<p class="nota">Uma paragem é um período de 10 s ou mais em que a velocidade (média de 5 s) ficou abaixo de 0,3 m/s (≈ 1 km/h). O programa encontrou-as sozinho.</p>
<div class="cartao">{svg_tempo}
<table>
<thead><tr><th>Paragem</th><th>Motivo</th><th>Começou aos</th><th>Duração</th><th>Distância já percorrida</th></tr></thead>
<tbody>
{"".join(f"<tr><td>P{k+1}</td><td>{pg['nome'].capitalize()}</td><td>{int(pg['t0']//60)} min {f(pg['t0']%60,0)} s</td><td>{f(pg['dur'],0)} s</td><td>{f(pg['s'],0)} m</td></tr>" for k, pg in enumerate(paragens))}
</tbody></table>
<p class="nota">Velocidade média contando as paragens: {f(dist/dur*3.6,2)} km/h · sem as paragens: {f(vmed_coord,2)} km/h (ambas pela distância das coordenadas).</p>
</div>

<h2>6. Limitações</h2>
<div class="cartao">
<ul>
<li>A precisão horizontal do GPS andou entre {f(d.hacc.min(),1)} m e {f(d.hacc.max(),1)} m — maior do que muitos troços entre pontos, por isso a distância tem erro.</li>
<li>Distância ÷ tempo a andar dá {f(vmed_coord,2)} km/h e a média do sensor dá {f(vmed,2)} km/h: os dois métodos medem coisas diferentes e o ruído das coordenadas pode alongar ou encurtar o percurso.</li>
<li>Parado, o GPS continua a "mexer-se" uns metros; por isso, nas paragens, a distância não é contada e o traçado mostra só o ponto central.</li>
<li>A altitude do telemóvel varia poucos metros; foi suavizada (média móvel de 15 pontos) e o declive calculado em janelas de 20 m.</li>
<li>A velocidade vem do sensor do telemóvel (app phyphox) e não só do relevo: passadeiras, curvas e conversa também mudam o ritmo.</li>
</ul>
</div>
</main>
<footer>
Joaquim Paulino (Quim Manel) · Mestrado em Educação em Informática ·
Dados recolhidos com phyphox (Samsung Galaxy A56) · Página gerada com Python (pandas, numpy) a partir de <code>gerar.py</code> ·
Mapa de fundo © colaboradores do OpenStreetMap.<br><a href="Caderno_Executado_do_Passeio.html">Caderno executado (HTML)</a> · <a href="Caderno_do_Passeio.ipynb" download>Notebook Python (.ipynb)</a> · <a href="https://github.com/QuimManel/Passeio">Código e dados no GitHub</a>
</footer>

<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<script>
const P = {json.dumps(geo)};
const C = {cores_js};
const PG = {paragens_js};
function cor(k) {{ let c = C[0][1]; for (const [lo, cc] of C) if (k >= lo) c = cc; return c; }}
try {{
  const m = L.map('mapa');
  L.tileLayer('https://tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png',
    {{ maxZoom: 19, attribution: '© colaboradores do <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>' }}).addTo(m);
  L.polyline(P.filter(p => p[3]).map(p => [p[0], p[1]]), {{ color: '#1a1a1a', weight: 9 }}).addTo(m);
  for (let i = 0; i < P.length - 1; i++) if (P[i][3] && P[i+1][3])
    L.polyline([[P[i][0], P[i][1]], [P[i+1][0], P[i+1][1]]], {{ color: cor(P[i][2]), weight: 6, opacity: 1 }})
     .bindTooltip(P[i][2].toFixed(1).replace('.', ',') + ' km/h').addTo(m);
  L.circleMarker([P[0][0], P[0][1]], {{ radius: 7, color: '#1a1a1a', fillColor: '#fff', fillOpacity: 1 }})
   .bindTooltip('Partida / chegada').addTo(m);
  for (const [la, lo, t] of PG)
    L.marker([la, lo], {{ icon: L.divIcon({{ className: '', html: '<div style="background:#1a1a1a;color:#fff;font:700 12px system-ui;padding:3px 6px;border-radius:4px">' + t.split(' · ')[0] + '</div>' }}) }})
     .bindTooltip(t).addTo(m);
  m.fitBounds(P.map(p => [p[0], p[1]]), {{ padding: [20, 20] }});
}} catch (e) {{ document.getElementById('mapa').textContent = 'Mapa interativo indisponível.'; }}
</script>
</body>
</html>"""
open("index.html", "w", encoding="utf-8").write(html)
print(f"dist={dist:.1f} dur={dur:.2f} vmed={vmed:.2f} corr={corr:.2f}", por_terreno.to_dict(), [round(p['kmh'],2) for p in parciais])
