"""Gera index.html a partir do registo GPS (phyphox, iPhone) de 19-11-2026.
Uso: python3 gerar.py dados.xlsx
Autor: Joaquim Paulino (Quim Manel) — Mestrado em Educação em Informática
"""
import sys, json, math
import numpy as np
import pandas as pd

FICH = sys.argv[1] if len(sys.argv) > 1 else "dados/localizacao_gps_2026-11-19.xlsx"
d = pd.read_excel(FICH, sheet_name="Raw Data")
d.columns = ["t", "lat", "lon", "alt", "altw", "v", "dir", "dist", "hacc", "vacc", "sat"]

# ---------- cálculos ----------
R = 6371008.8
lat0 = math.radians(d.lat.mean())
x = np.radians(d.lon - d.lon.mean()) * math.cos(lat0) * R   # metros (este)
y = np.radians(d.lat - d.lat.mean()) * R                     # metros (norte)
seg = np.hypot(np.diff(x), np.diff(y))
s = np.concatenate([[0], np.cumsum(seg)])                    # distância acumulada (m)
d["s"] = s
d["kmh"] = d.v * 3.6
dur = d.t.iloc[-1] - d.t.iloc[0]
dist = s[-1]
vmed_coord = dist / dur * 3.6
vmed = float(d.kmh.mean())   # média do sensor de velocidade

# altitude suavizada (média móvel 15 pontos) e declive em janelas de 20 m
d["alt_s"] = d.alt.rolling(15, center=True, min_periods=1).mean()
alt_i = np.interp(np.arange(0, dist, 1.0), s, d.alt_s)
def declive_em(si):
    a, b = max(si - 10, 0), min(si + 10, dist - 1)
    return (np.interp(b, np.arange(len(alt_i)), alt_i) - np.interp(a, np.arange(len(alt_i)), alt_i)) / (b - a) * 100
d["decl"] = [declive_em(v) for v in s]
d["kmh_s"] = d.kmh.rolling(5, center=True, min_periods=1).mean()

def terreno(p):
    return "subida" if p > 1.5 else ("descida" if p < -1.5 else "plano")
d["terreno"] = d.decl.apply(terreno)
por_terreno = d.groupby("terreno").agg(kmh=("kmh", "mean"), n=("kmh", "size"))
corr = float(np.corrcoef(d.decl, d.kmh_s)[0, 1])

# parciais de 50 m
parciais = []
for i in range(0, int(dist // 50)):   # só blocos completos de 50 m
    a, b = i * 50, min((i + 1) * 50, dist)
    ta, tb = np.interp([a, b], s, d.t)
    m = (d.s >= a) & (d.s <= b)
    parciais.append(dict(a=a, b=b, seg=tb - ta, kmh=(b - a) / (tb - ta) * 3.6,
                         decl=float(d.decl[m].mean())))

desnivel_sub = float(np.clip(np.diff(d.alt_s), 0, None).sum())
desnivel_desc = float(-np.clip(np.diff(d.alt_s), None, 0).sum())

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
W, H, P = 560, 560, 30
sc = min((W - 2 * P) / (x.max() - x.min()), (H - 2 * P) / (y.max() - y.min()))
X = P + (x - x.min()) * sc + ((W - 2 * P) - (x.max() - x.min()) * sc) / 2
Y = H - P - (y - y.min()) * sc - ((H - 2 * P) - (y.max() - y.min()) * sc) / 2
linhas = []
linhas.append('<polyline fill="none" stroke="#1a1a1a" stroke-width="9" stroke-linecap="round" stroke-linejoin="round" points="'
              + " ".join(f"{a:.1f},{b:.1f}" for a, b in zip(X, Y)) + '"/>')
for i in range(len(X) - 1):
    linhas.append(f'<line x1="{X[i]:.1f}" y1="{Y[i]:.1f}" x2="{X[i+1]:.1f}" y2="{Y[i+1]:.1f}" '
                  f'stroke="{cor(d.kmh_s[i])}" stroke-width="6" stroke-linecap="round"/>')
# marcos de 100 m
for m in range(100, int(dist), 100):
    k = np.searchsorted(s, m)
    linhas.append(f'<circle cx="{X[k]:.1f}" cy="{Y[k]:.1f}" r="9" fill="#fff" stroke="#1a1a1a" stroke-width="1.5"/>'
                  f'<text x="{X[k]:.1f}" y="{Y[k]+3.5:.1f}" text-anchor="middle" font-size="9" font-weight="700">{m}</text>')
linhas.append(f'<circle cx="{X[0]:.1f}" cy="{Y[0]:.1f}" r="7" fill="#1a1a1a"/>'
              f'<text x="{X[0]+12:.1f}" y="{Y[0]-8:.1f}" font-size="12" font-weight="700">Partida / chegada</text>')
# barra de escala 50 m e norte
linhas.append(f'<line x1="{P}" y1="{H-12}" x2="{P+50*sc:.1f}" y2="{H-12}" stroke="#1a1a1a" stroke-width="3"/>'
              f'<text x="{P}" y="{H-18}" font-size="11">50 m</text>'
              f'<text x="{W-P}" y="{P}" text-anchor="end" font-size="14" font-weight="700">N ↑</text>')
svg_mapa = f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Traçado da volta colorido por velocidade">{"".join(linhas)}</svg>'

# ---------- SVG 2: relevo + velocidade ----------
W2, H2, L, Rm, T, B = 900, 380, 55, 55, 20, 40
def px(sv): return L + sv / dist * (W2 - L - Rm)
amin, amax = math.floor(d.alt_s.min()), math.ceil(d.alt_s.max())
def pa(a): return T + (amax - a) / (amax - amin) * (H2 - T - B)
vmax = 9
def pv(v): return T + (vmax - v) / vmax * (H2 - T - B)
g = []
# faixas de terreno
for i in range(len(d) - 1):
    g.append(f'<rect x="{px(s[i]):.1f}" y="{H2-B}" width="{px(s[i+1])-px(s[i])+0.4:.1f}" height="8" fill="{TERR[d.terreno[i]]}"/>')
# área de altitude
pts = " ".join(f"{px(a):.1f},{pa(b):.1f}" for a, b in zip(s, d.alt_s))
g.append(f'<polygon points="{px(0):.1f},{H2-B} {pts} {px(dist):.1f},{H2-B}" fill="#e9e4df" stroke="#9c9088" stroke-width="1"/>')
# grelha + eixos
for v in range(0, vmax + 1, 3):
    g.append(f'<line x1="{L}" x2="{W2-Rm}" y1="{pv(v):.1f}" y2="{pv(v):.1f}" stroke="#ddd" stroke-dasharray="3 3"/>'
             f'<text x="{W2-Rm+6}" y="{pv(v)+4:.1f}" font-size="11">{v}</text>')
for a in range(amin, amax + 1, 2):
    g.append(f'<text x="{L-6}" y="{pa(a)+4:.1f}" font-size="11" text-anchor="end" fill="#6b625c">{a}</text>')
for m in range(0, int(dist) + 1, 100):
    g.append(f'<text x="{px(m):.1f}" y="{H2-12}" font-size="11" text-anchor="middle">{m} m</text>')
g.append(f'<text x="4" y="{T-6}" font-size="11" fill="#6b625c">altitude (m)</text>'
         f'<text x="{W2-Rm+6}" y="{T-6}" font-size="11">km/h</text>')
# velocidade colorida
for i in range(len(d) - 1):
    g.append(f'<line x1="{px(s[i]):.1f}" y1="{pv(d.kmh_s[i]):.1f}" x2="{px(s[i+1]):.1f}" y2="{pv(d.kmh_s[i+1]):.1f}" '
             f'stroke="{cor(d.kmh_s[i])}" stroke-width="3" stroke-linecap="round"/>')
g.append(f'<line x1="{L}" x2="{W2-Rm}" y1="{pv(vmed):.1f}" y2="{pv(vmed):.1f}" stroke="#1a1a1a" stroke-width="1.2" stroke-dasharray="6 4"/>'
         f'<text x="{L+6}" y="{pv(vmed)-6:.1f}" font-size="11" font-weight="700">média {f(vmed,2)} km/h</text>')
svg_perfil = f'<svg viewBox="0 0 {W2} {H2}" role="img" aria-label="Altitude e velocidade ao longo da distância">{"".join(g)}</svg>'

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
geo = [[round(a, 6), round(o, 6), round(k, 2)] for a, o, k in zip(d.lat, d.lon, d.kmh_s)]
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
<title>Sobe e desce · Relevo e ritmo de um passeio</title>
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
.numeros {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:12px; margin:26px 0 }}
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
  <div class="kicker">Caderno de campo · Passeio · 19 nov 2026</div>
  <h1>Sobe e desce</h1>
  <p class="sub">Será que o relevo explica o ritmo de uma volta a pé?</p>
</header>
<main>
<section class="numeros">
  <div><b>{f(dist,0)} m</b><span>distância (calculada das coordenadas)</span></div>
  <div><b>{int(dur//60)} min {f(dur%60,0)} s</b><span>duração</span></div>
  <div><b>{f(vmed,2)} km/h</b><span>velocidade média (sensor)</span></div>
  <div><b>{f(d.alt_s.max()-d.alt_s.min(),1)} m</b><span>diferença entre o ponto mais alto e o mais baixo</span></div>
  <div><b>{len(d)}</b><span>posições GPS (≈ 1 por segundo)</span></div>
</section>

<div class="destaque">Nas <b>subidas</b> andei em média a <b>{f(kt['subida'],2)} km/h</b>, no <b>plano</b> a <b>{f(kt['plano'],2)} km/h</b>
e nas <b>descidas</b> a <b>{f(kt['descida'],2)} km/h</b>. A correlação entre declive e velocidade é <b>r = {f(corr,2)}</b>.</div>

<h2>1. O traçado</h2>
<p class="nota">Cada troço está colorido pela velocidade (média móvel de 5 s). Os círculos brancos marcam cada 100 m.</p>
<div class="duas">
  <div class="cartao">{svg_mapa}</div>
  <div class="cartao"><div id="mapa" aria-label="Mapa interativo"></div></div>
</div>
<div class="legenda">{leg}</div>

<h2>2. Relevo e velocidade lado a lado</h2>
<p class="nota">Área cinzenta: altitude (escala à esquerda). Linha colorida: velocidade (escala à direita).
Faixa inferior: terreno — <span style="color:{TERR['subida']}">■ subida</span> (declive &gt; 1,5 %),
<span style="color:{TERR['plano']}">■ plano</span>, <span style="color:{TERR['descida']}">■ descida</span> (&lt; −1,5 %).</p>
<div class="cartao">{svg_perfil}</div>

<h2>3. Parciais de 50 metros</h2>
<p class="nota">Velocidade média em cada bloco de 50 m (distância das coordenadas ÷ tempo, por isso um pouco acima do sensor) e, por baixo, o declive médio desse bloco.
O mais lento foi {int(mais_lenta['a'])}–{int(mais_lenta['b'])} m ({f(mais_lenta['kmh'],1)} km/h);
o mais rápido foi {int(mais_rapida['a'])}–{int(mais_rapida['b'])} m ({f(mais_rapida['kmh'],1)} km/h).</p>
<div class="cartao">{svg_parc}</div>

<h2>4. Resumo por tipo de terreno</h2>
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

<h2>5. Limitações</h2>
<div class="cartao">
<ul>
<li>A precisão horizontal do GPS andou entre {f(d.hacc.min(),1)} m e {f(d.hacc.max(),1)} m — maior do que muitos troços entre pontos, por isso a distância tem erro.</li>
<li>Distância ÷ tempo dá {f(vmed_coord,2)} km/h, mais do que a média do sensor ({f(vmed,2)} km/h): o ruído das coordenadas acrescenta "zigue-zagues" que alongam o percurso calculado.</li>
<li>A altitude do telemóvel varia poucos metros; foi suavizada (média móvel de 15 pontos) e o declive calculado em janelas de 20 m.</li>
<li>A velocidade vem do sensor do iPhone (app phyphox) e não só do relevo: passadeiras, curvas e conversa também mudam o ritmo.</li>
</ul>
</div>
</main>
<footer>
Joaquim Paulino (Quim Manel) · Mestrado em Educação em Informática ·
Dados recolhidos com phyphox (iPhone) · Página gerada com Python (pandas, numpy) a partir de <code>gerar.py</code> ·
Mapa de fundo © colaboradores do OpenStreetMap.
</footer>

<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<script>
const P = {json.dumps(geo)};
const C = {cores_js};
function cor(k) {{ let c = C[0][1]; for (const [lo, cc] of C) if (k >= lo) c = cc; return c; }}
try {{
  const m = L.map('mapa');
  L.tileLayer('https://tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png',
    {{ maxZoom: 19, attribution: '© colaboradores do <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>' }}).addTo(m);
  L.polyline(P.map(p => [p[0], p[1]]), {{ color: '#1a1a1a', weight: 9 }}).addTo(m);
  for (let i = 0; i < P.length - 1; i++)
    L.polyline([[P[i][0], P[i][1]], [P[i+1][0], P[i+1][1]]], {{ color: cor(P[i][2]), weight: 6, opacity: 1 }})
     .bindTooltip(P[i][2].toFixed(1).replace('.', ',') + ' km/h').addTo(m);
  L.circleMarker([P[0][0], P[0][1]], {{ radius: 7, color: '#1a1a1a', fillColor: '#fff', fillOpacity: 1 }})
   .bindTooltip('Partida / chegada').addTo(m);
  m.fitBounds(P.map(p => [p[0], p[1]]), {{ padding: [20, 20] }});
}} catch (e) {{ document.getElementById('mapa').textContent = 'Mapa interativo indisponível.'; }}
</script>
</body>
</html>"""
open("index.html", "w", encoding="utf-8").write(html)
print(f"dist={dist:.1f} dur={dur:.2f} vmed={vmed:.2f} corr={corr:.2f}", por_terreno.to_dict(), [round(p['kmh'],2) for p in parciais])
