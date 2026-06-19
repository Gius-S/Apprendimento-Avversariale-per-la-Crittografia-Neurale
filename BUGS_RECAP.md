# Recap errori e bug — MAI-CryptoNN

> Documento di revisione del codice del progetto *Adversarial Neural Cryptography*.
> Data revisione: 2026-06-18.
> File analizzati: `src/config.py`, `src/models.py`, `src/train.py`, `src/evaluate.py`, `src/plot.py`, `src/main.py`, `src/diagnostica.py`, `src/esperimento_seed.py`, `src/avalanche_test.py`.

I problemi sono classificati in **quattro livelli di gravità**:

| Livello | Significato |
|---------|-------------|
| 🔴 **P0 – Critico** | Compromette la correttezza dell'esecuzione, l'affidabilità dei risultati o la portabilità. Richiede fix prima di qualsiasi esperimento. |
| 🟠 **P1 – Funzionale** | Impatta la riproducibilità, l'output atteso o la coerenza con la documentazione. Fix consigliato. |
| 🟡 **P2 – Minore / Code smell** | Non rompe nulla, ma è rumore tecnico, ridondanza o stile da pulire. |
| 🟢 **P3 – Cosmetico** | Typo, commento fuorviante, formattazione. |

---

## 🟡 P2 — Bug minori / code smell

### B-08 — `plt.show()` blocca l'esecuzione in ambienti non interattivi
**File:** `src/plot.py:29, 61, 99, 184, 226`

Ogni funzione di plotting chiama `plt.show()` dopo `plt.savefig()`. In ambienti headless (server SSH, CI) questo può bloccare o fallire silenziosamente.

**Fix (opzionale):** rimuovere `plt.show()` (gli script tipici salvano i grafici e basta), o proteggerlo con:
```python
if not os.environ.get("HEADLESS"):
    plt.show()
```

---

### B-11 — Soglia avalanche effect troppo sensibile al rumore
**File:** `src/diagnostica.py:199`

```python
threshold = 0.01
```

Con Tanh e operazioni in virgola mobile, gli output di Alice hanno magnitudine ~0.5. Una soglia 0.01 cattura anche il **rumore numerico**, gonfiando il conteggio degli elementi "modificati". Una soglia 0.1–0.3 darebbe una misura più conservativa e realistica.

---

### B-15 — `train.py`: `eve_bits_wrong` è una loss continua, non un conteggio bit
**File:** `src/train.py:52, 82`

```python
eve_bits_wrong = torch.sum(torch.abs(P - P_eve) / 2.0, dim=1).mean()
```

Poiché `P_eve ∈ (-1, 1)` (output Tanh), `|P - P_eve| / 2 ∈ [0, 1]` è **continuo**, non un conteggio discreto di bit. Misura la vicinanza L1 normalizzata, non i bit discretamente sbagliati.

Questa è la loss usata nel paper originale, ma c'è una discrepanza con `evaluate.py`, che calcola il conteggio discreto tramite `to_bits()`. Durante il training le curve possono mostrare `eve ≈ 8.0 bit`, mentre in valutazione si può ottenere `eve ≈ 7.5 bit` (o viceversa) a causa dell'arrotondamento.

**Fix (opzionale):** usare la stessa metrica in training e valutazione, oppure documentare esplicitamente la differenza.

---

## 📋 Tabella riepilogativa

| # | ID | Gravità | File | Sintomo |
|---|----|---------|------|---------|
| 1 | B-08 | 🟡 P2 | `plot.py` | `plt.show()` blocca in ambienti non interattivi |
| 2 | B-11 | 🟡 P2 | `diagnostica.py` | Soglia avalanche 0.01 troppo bassa |
| 3 | B-15 | 🟡 P2 | `train.py` | Loss continua ≠ conteggio bit di `evaluate()` |

---

