# Passeio em Ribamar, pagar propinas e comprar pão

A pergunta é se o relevo explica o ritmo de um passeio a pé, sem contar as paragens. Os dados são de um passeio de cerca de 730 m e 10 minutos, em Ribamar, com duas paragens (pagar propinas e comprar pão), registado a 26 de novembro de 2026 com a app phyphox num Samsung Galaxy A56.

- `index.html` — a página final, com o traçado, um mapa interativo, o perfil de relevo e velocidade, as parciais de 50 m, um resumo por tipo de terreno e as paragens detetadas automaticamente.
- `gerar.py` — o script Python (pandas, numpy) que lê os dados, deteta as paragens e gera o `index.html`.
- `dados/localizacao_gps_2026-11-26.csv` — o registo GPS original, com 595 posições.

Para gerar de novo a página:

```bash
pip install pandas numpy
python3 gerar.py dados/localizacao_gps_2026-11-26.csv
```

Joaquim Paulino (Quim Manel) · Mestrado em Educação em Informática
