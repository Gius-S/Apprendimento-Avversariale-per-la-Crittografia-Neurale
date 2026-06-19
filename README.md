# Adversarial Neural Cryptography

Implementazione in PyTorch della crittografia neurale avversariale proposta da Abadi & Andersen (2016).

> **Riferimento:** Martin Abadi, David G. Andersen — *Learning to Protect Communications with Adversarial Neural Cryptography*, Google Brain, 2016. [[arXiv:1610.06918]](https://arxiv.org/abs/1610.06918)

---

## Descrizione

Il paper dimostra che reti neurali artificiali possono **imparare autonomamente a cifrare e decifrare messaggi**, senza che venga fornito loro alcun algoritmo crittografico esplicito. Il sistema si basa su un training avversariale in cui tre agenti — Alice, Bob ed Eve — competono tra loro.

### Gli agenti

| Agente | Ruolo |
|--------|-------|
| **Alice** | Cifra il messaggio in chiaro `P` usando la chiave `K`, producendo il ciphertext `C` |
| **Bob** | Decifra `C` usando la stessa chiave `K`, cercando di ricostruire `P` |
| **Eve** | Intercetta `C` senza conoscere `K`, cercando di ricostruire `P` |

### Obiettivo

- Alice e Bob vogliono **comunicare in segreto**: Bob deve ricostruire `P` con errore minimo.
- Alice e Bob vogliono anche che **Eve fallisca**: Eve deve fare peggio di una scelta casuale.
- Eve vuole **rompere la cifratura**: cerca di minimizzare il proprio errore di ricostruzione.

---

## Architetture a Confronto

Il progetto implementa e confronta **due architetture distinte**, permettendo di valutare empiricamente le scelte del paper originale rispetto a una versione semplificata.

### Architettura 1 — MLP puro (v2 del progetto, `arch="mlp"`)

Ciascun agente è un **MLP a tre layer lineari** con attivazione **Tanh**. Gli input e output sono vettori binari in `{-1, +1}`.

```
Alice:  (P || K)  →  Linear  →  Tanh  →  Linear  →  Tanh  →  Linear  →  Tanh  →  C
Bob:    (C || K)  →  Linear  →  Tanh  →  Linear  →  Tanh  →  Linear  →  Tanh  →  P_bob
Eve:    (C)       →  Linear  →  Tanh  →  Linear  →  Tanh  →  Linear  →  Tanh  →  P_eve
```

**Perché Linear e non Conv1d:**
Un messaggio binario in `{-1, +1}` è un vettore di simboli indipendenti, non una sequenza temporale. `Conv1d` presuppone che bit vicini abbiano una relazione spaziale rilevante (come in audio o testo), ipotesi non giustificata per messaggi casuali uniformi. `Linear` tratta ogni posizione in modo uguale, dimensioni sempre prevedibili, nessun calcolo di stride/padding.

**Perché Tanh e non LeakyReLU:**
L'output deve stare in `(-1, +1)` per essere coerente con i bit in `{-1, +1}`. Tanh garantisce questo su tutti i layer, è simmetrica attorno a zero e produce gradiente non nullo ovunque (no Dying ReLU).

---

### Architettura 2 — FC + Conv1d (paper originale, `arch="conv"`)

Architettura **Mix & Transform** fedele ad Abadi & Andersen (2016): un layer FC iniziale miscela chiave e plaintext, poi un blocco di layer Conv1d apprende trasformazioni locali sulla rappresentazione mixata.

```
Alice:  (P || K)  →  Linear  →  Tanh  →  [reshape (1, hidden)]
                  →  Conv1d(1→2, k=4, s=1)  →  Tanh
                  →  Conv1d(2→4, k=2, s=2)  →  Tanh
                  →  Conv1d(4→4, k=1, s=1)  →  Tanh
                  →  flatten  →  Linear  →  Tanh  →  C
Bob:    identico ad Alice con input (C || K)
Eve:    identico con input C (senza chiave, FC iniziale N×2N)
```

**Perché FC prima di Conv1d:**
Il layer FC ("mixing layer") rimappa l'input in uno spazio `hidden` in cui i bit di messaggio e di chiave risultano già combinati. I layer Conv1d successivi applicano trasformazioni locali su questa rappresentazione: la _localizzazione_ (quali regioni combinare) è una proprietà **appresa**, non pre-specificata come in image processing.

**Dimensioni dopo il blocco Conv (con `hidden_mixed=32`, dove `hidden_mixed = MSG_LEN * 2 = 32`):**
  | Layer | Canali in → out | Kernel | Stride | Lunghezza |
  |-------|-----------------|--------|--------|-----------|
  | Conv1 | 1 → 2 | 4 | 1 (pad=2) | 32 → 32 |
  | Conv2 | 2 → 4 | 2 | 2 | 32 → 16 |
  | Conv3 | 4 → 4 | 1 | 1 | 16 → 16 |
  | Conv4 | 4 → 1 | 1 | 1 | 16 → 16 |
  | Flatten | — | — | — | **16** |
  | Linear | 16 → 16 | — | — | — |

---

## Funzioni di Loss

Il training alterna due fasi distinte:

**Fase 1 — Training di Eve:**

$$\mathcal{L}_{\text{Eve}} = \frac{1}{N} \sum_{i=1}^{N} |P_i - P_{\text{eve},i}|$$

**Fase 2 — Training di Alice e Bob:**

$$\mathcal{L}_{\text{AB}} = \mathcal{L}_{\text{Bob}} + (1 - \mathcal{L}_{\text{Eve}})^2$$

Il termine quadratico $(1 - \mathcal{L}_{\text{Eve}})^2$ vale zero quando Eve è già al livello della baseline casuale ($\mathcal{L}_{\text{Eve}} \approx 1$), evitando che Alice venga penalizzata oltre il necessario. Garantisce inoltre un gradiente ben definito in tutto il dominio, a differenza della formulazione lineare $\mathcal{L}_{\text{Bob}} - \mathcal{L}_{\text{Eve}}$ che può causare instabilità nel training.

---

## Risultati attesi

Dopo un sufficiente numero di epoche di training, il sistema converge a una configurazione in cui:

- Bob ricostruisce il messaggio con errore prossimo a **0 bit**.
- Eve ottiene un errore prossimo a **N/2 = 8 bit** (equivalente a una scelta casuale su `{-1, +1}`), dimostrando che non è riuscita ad apprendere nulla di utile dal ciphertext.

Il confronto tra le due architetture (grafici generati da `plot_arch_comparison()`) permette di osservare:
- **Velocità di convergenza**: MLP tende a convergere in modo più regolare; Conv può mostrare oscillazioni maggiori nelle prime epoche.
- **Stabilità del training avversariale**: dipende fortemente dal seed e dalla casualità del training; entrambe le architetture raggiungono risultati comparabili.

### Nota sui risultati preliminari (esecuzione del 2026-06-19)

Nell'esecuzione recente di `main.py` con le configurazioni standard (`HIDDEN_SIZE=32`, `BATCH_SIZE=4096`, 250 epoche) sono stati ottenuti:

- **Architettura MLP**: Bob 1.22 bit errorrati (92.3% accuratezza), Eve 7.23 bit errorrati (54.8% accuratezza).
- **Architettura Conv**: Bob 0.00 bit errorrati (100.0% accuratezza), Eve 7.34 bit errorrati (54.2% accuratezza).

Gli esperimenti sui semi (`esperimento_seed.py`) su 5 seed (42, 100, 123, 500, 999) hanno dato:

- **MLP**: media Bob = 1.18 bit, media Eve (train) = 7.02 bit, media Eve (robustezza) = 4.39 bit.
- **Conv**: media Bob = 0.20 bit, media Eve (train) = 7.41 bit, media Eve (robustezza) = 6.73 bit.

L'analisi dell'effetto valanga (`avalanche_test.py`) sul seed 123 ha mostrato:

- **MLP**: flip plaintext → 7.48/16 bit modificati, flip chiave → 12.51/16 bit modificati.
- **Conv**: flip plaintext → 9.22/16 bit modificati, flip chiave → 5.75/16 bit modificati.
  (Baseline crittografica ideale: 8.0 elementi modificati).

Questi risultati confermano che solo l'architettura Conv raggiunge gli obiettivi teorici (Bob≈0, Eve≈8) in termini di robustezza, mentre l'MLP mostra un'alta accuratezza di Bob ma non la perfezione teorica e una minore capacità di diffondere l'informazione.

---

## Struttura del progetto

Il codice è organizzato in moduli separati, ciascuno con una responsabilità unica.

| File | Responsabilità |
|------|---------------|
| `config.py` | Centralizza tutti gli iperparametri e le costanti (dimensioni, learning rate, percorsi, device). |
| `models.py` | Definisce `CryptoNet` (MLP), `CryptoNetConv` (FC+Conv1d) e la factory `build_agents(arch)`. |
| `train.py` | Loop di training avversariale. Include funzioni per training standard, retraining di Eve per robustezza e salvataggio pesi. |
| `evaluate.py` | Valuta le performance dopo il training misurando i bit errati medi per Bob ed Eve. |
| `plot.py` | Genera i grafici principali di addestramento e confronto architetture (curve di training, confronto MLP vs Conv). |
| `main.py` | Entry point che esegue il training di entrambe le architetture in sequenza e produce i grafici di confronto principale. |
| `diagnostica.py` | Contiene la funzione per l'analisi dell'effetto valanga (avalanche effect). |
| `debug_utils.py` | Raccolta di utility per debugging e visualizzazioni: ispezione di gradienti, attivazioni e pesi, test forward e loss, diagnostica completa, e funzioni di plotting per valutazione e esempi di messaggio. |
| `esperimento_seed.py` | Esegue esperimenti sistematici con diversi semi per valutare la robustezza dei risultati rispetto all'inizializzazione. |
| `avalanche_test.py` | Esegue l'analisi di avalanche per valutare come piccole modifiche all'input influenzano l'output. |
| `genera_fig1.py` | Genera specificamente il grafico di confronto tra funzioni di loss (quadratica vs lineare). |

---

## Requisiti

```
Dipendenze principali: torch, numpy, matplotlib
Python >= 3.9
PyTorch >= 2.0  (necessario per il supporto MPS su Apple Silicon)
```

---

## Utilizzo

**Training completo (entrambe le architetture + confronto):**
```bash
cd src
python main.py
```

**Solo architettura MLP:**
```python
from models import build_agents
from train  import train, save_weights
alice, bob, eve = build_agents(arch="mlp")
history = train(alice, bob, eve, arch_label="MLP")
save_weights(alice, bob, eve)
```

**Solo architettura Conv:**
```python
from models import build_agents
from train  import train, save_weights_conv
alice, bob, eve = build_agents(arch="conv")
history = train(alice, bob, eve, arch_label="Conv")
save_weights_conv(alice, bob, eve)
```

**Esperimenti con diversi semi:**
```bash
cd src
python esperimento_seed.py
```

**Analisi di avalanche:**
```bash
cd src
python avalanche_test.py
```

**Genera figura 1 (confronto loss):**
```bash
cd src
python genera_fig1.py
```

**Debugging e diagnostica avanzata:**
```bash
cd src
python -c "from debug_utils import full_diagnostics; from models import build_agents; from train import train; alice, bob, eve = build_agents(arch='mlp'); train(alice, bob, eve); full_diagnostics(alice, bob, eve)"
```
Oppure utilizzare le funzioni individuali da `debug_utils.py` per:
- Ispezionare gradienti (`check_gradients`)
- Analizzare attivazioni (`check_activations`) 
- Controllare pesi (`check_weights`)
- Verificare forward pass (`check_forward`)
- Analizzare loss step per step (`check_loss_step`)
- Generare plot di valutazione (`plot_evaluation`)
- Visualizzare esempi di messaggio (`plot_message_example`)

---

## Riferimenti

- Abadi, M., Andersen, D. G. (2016). *Learning to Protect Communications with Adversarial Neural Cryptography*. [arXiv:1610.06918](https://arxiv.org/abs/1610.06918)
- Goodfellow, I. et al. (2014). *Generative Adversarial Networks*. [arXiv:1406.2661](https://arxiv.org/abs/1406.2661)