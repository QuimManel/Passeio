# Sobe e desce — relevo e ritmo de um passeio

A pergunta é se o relevo explica o ritmo de uma volta a pé. Os dados são de um passeio de cerca de 550 m, registado a 19 de novembro de 2026 com a app phyphox num iPhone.

- `index.html` — a página final, com traçado, mapa interativo, perfil de relevo e velocidade, parciais de 50 m e resumo por tipo de terreno.
- `gerar.py` — o script Python (pandas, numpy) que lê os dados e gera o `index.html`.
- `dados/localizacao_gps_2026-11-19.xlsx` — o registo GPS original, com 357 posições.

Para gerar de novo a página:

```bash
pip install pandas numpy openpyxl
python3 gerar.py dados/localizacao_gps_2026-11-19.xlsx
```

Joaquim Paulino (Quim Manel) · Mestrado em Educação em Informática
