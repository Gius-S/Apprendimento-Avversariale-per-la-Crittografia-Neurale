import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from config import DEVICE, MSG_LEN, KEY_LEN, BATCH_SIZE

def check_gradients(model, model_name="model"):
    """
    Stampa la norma del gradiente per ogni layer del modello.
    Da chiamare subito dopo .backward() per verificare che i gradienti
    fluiscano correttamente (rileva vanishing o exploding gradients).
    """
    print(f"\n--- Gradienti: {model_name} ---")
    for name, param in model.named_parameters():
        if param.grad is not None:
            norm = param.grad.norm().item()
            if norm <= 1e-6:
                status = "💀 VANISHING"
            elif norm >= 10:
                status = "💥 EXPLODING"
            else:
                status = "✅"
            print(f"  {name:30s} | grad_norm = {norm:.6f}  {status}")
        else:
            print(f"  {name:30s} | grad = None")

def check_activations(model, model_name="model", in_size=None):
    """
    Esegue un forward pass casuale per rilevare la saturazione delle attivazioni.
    Con l'architettura Linear+Tanh, valori std vicini a 0 indicano che 
    i neuroni producono ±1 e smettono di trasmettere gradiente utile.
    """
    if in_size is None:
        in_size = MSG_LEN

    model.eval()
    model.to(DEVICE)
    x = torch.randn(32, in_size).to(DEVICE)

    print(f"\n--- Attivazioni: {model_name} ---")
    hooks = []
    layer_outputs = {}

    def make_hook(name):
        def hook(module, input, output):
            layer_outputs[name] = output.detach()
        return hook

    for name, layer in model.named_modules():
        if isinstance(layer, (nn.Linear, nn.Tanh, nn.Conv1d)):
            hooks.append(layer.register_forward_hook(make_hook(name)))

    with torch.no_grad():
        model(x)

    for name, out in layer_outputs.items():
        flat = out.flatten()
        print(f"  {name:30s} | mean={flat.mean().item():+.4f}  std={flat.std().item():.4f}  "
              f"min={flat.min().item():+.4f}  max={flat.max().item():+.4f}")

    for h in hooks:
        h.remove()
    model.train()

def check_weights(model, model_name="model"):
    """
    Stampa media e deviazione standard dei pesi di ogni layer.
    Utile per rilevare pesi collassati a zero o esplosione dei parametri.
    """
    print(f"\n--- Pesi: {model_name} ---")
    for name, param in model.named_parameters():
        data = param.data.flatten()
        print(f"  {name:30s} | mean={data.mean().item():+.4f}  std={data.std().item():.4f}  "
              f"min={data.min().item():+.4f}  max={data.max().item():+.4f}")


def check_forward(alice, bob, eve):
    """
    Esegue un singolo forward pass e stampa i valori continui intermedi.
    Verifica che il ciphertext C non sia saturato a ±1.
    """
    alice.eval(); bob.eval(); eve.eval()
    alice.to(DEVICE); bob.to(DEVICE); eve.to(DEVICE)

    P = torch.randint(0, 2, (1, MSG_LEN)).float() * 2 - 1
    K = torch.randint(0, 2, (1, KEY_LEN)).float() * 2 - 1
    P, K = P.to(DEVICE), K.to(DEVICE)

    with torch.no_grad():
        C     = alice(torch.cat([P, K], dim=1))
        P_bob = bob(torch.cat([C, K], dim=1))
        P_eve = eve(C)

    print("\n--- Forward pass singolo esempio ---")
    print(f"  P     (originale): {P.squeeze().tolist()}")
    print(f"  C     (continuo):  {[round(v, 3) for v in C.squeeze().tolist()]}")
    print(f"  P_bob (continuo):  {[round(v, 3) for v in P_bob.squeeze().tolist()]}")
    print(f"  P_eve (continuo):  {[round(v, 3) for v in P_eve.squeeze().tolist()]}")

    c_vals = C.squeeze()
    print(f"\n  C — mean={c_vals.mean().item():+.4f}  std={c_vals.std().item():.4f}  "
          f"min={c_vals.min().item():+.4f}  max={c_vals.max().item():+.4f}")

    alice.train(); bob.train(); eve.train()

def check_loss_step(alice, bob, eve):
    """
    Esegue un forward pass completo e stampa le loss avversariali disaggregate.
    """
    P = torch.randint(0, 2, (BATCH_SIZE, MSG_LEN)).float() * 2 - 1
    K = torch.randint(0, 2, (BATCH_SIZE, KEY_LEN)).float() * 2 - 1
    P, K = P.to(DEVICE), K.to(DEVICE)

    with torch.no_grad():
        C     = alice(torch.cat([P, K], dim=1))
        P_bob = bob(torch.cat([C, K], dim=1))
        P_eve = eve(C)

        bob_bits_wrong = torch.sum(torch.abs(P - P_bob) / 2.0, dim=1).mean()
        eve_bits_wrong = torch.sum(torch.abs(P - P_eve) / 2.0, dim=1).mean()

        N_half = MSG_LEN / 2.0
        penalty = ((N_half - eve_bits_wrong) ** 2) / (N_half ** 2)
        loss_ab = bob_bits_wrong + penalty

    print("\n--- Loss step diagnostica ---")
    print(f"  Bob bits wrong        = {bob_bits_wrong.item():.4f}  {'✅' if bob_bits_wrong.item() < 1.0 else '⚠️'}")
    print(f"  Eve bits wrong        = {eve_bits_wrong.item():.4f}  {'✅' if eve_bits_wrong.item() > (N_half * 0.8) else '⚠️  Eve sta imparando troppo'}")
    print(f"  Penalità su Alice/Bob = {penalty.item():.6f}  {'✅ penalità bassa' if penalty.item() < 0.1 else '⚠️  penalità alta'}")
    print(f"  Loss totale Alice/Bob = {loss_ab.item():.6f}")

def full_diagnostics(alice, bob, eve):
    """Esegue tutte le diagnostiche in sequenza."""
    print("=" * 55)
    print("         DIAGNOSTICA COMPLETA E DEBUG")
    print("=" * 55)
    check_weights(alice, "Alice")
    check_weights(bob,   "Bob")
    check_weights(eve,   "Eve")
    check_activations(alice, "Alice", in_size=MSG_LEN + KEY_LEN)
    check_activations(bob,   "Bob",   in_size=MSG_LEN + KEY_LEN)
    check_activations(eve,   "Eve",   in_size=MSG_LEN)
    check_forward(alice, bob, eve)
    check_loss_step(alice, bob, eve)
    print("\n" + "=" * 55)


def plot_evaluation(results):
    """Genera un bar chart base delle metriche di errore."""
    fig, ax = plt.subplots(figsize=(7, 5))
    agents = ["Bob", "Eve", "Baseline casuale"]
    values = [results["bob_bit_errors"], results["eve_bit_errors"], results["random_baseline"]]
    colors = ["steelblue", "tomato", "lightgray"]
 
    bars = ax.bar(agents, values, color=colors, edgecolor="black", linewidth=1.2, width=0.5)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
                f"{val:.2f}", ha="center", va="bottom", fontsize=11, fontweight="bold")
 
    ax.set_ylim(0, MSG_LEN / 2 + 1)
    ax.set_ylabel("Bit errati", fontsize=12)
    ax.set_title("Valutazione finale: Bob vs Eve", fontsize=14, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.show()

def plot_message_example(P, C, P_bob, P_eve):
    """Visualizza un singolo esempio di cifratura come heatmap."""
    def to_numpy(t):
        return t.detach().cpu().numpy().reshape(1, -1)
 
    labels = ["P (originale)", "C (ciphertext)", "Bob (decifra)", "Eve (intercetta)"]
    data   = [to_numpy(P), to_numpy(C), to_numpy(P_bob), to_numpy(P_eve)]
 
    fig, axes = plt.subplots(4, 1, figsize=(12, 5))
    for ax, label, d in zip(axes, labels, data):
        im = ax.imshow(d, aspect="auto", cmap="RdYlGn", vmin=-1, vmax=1)
        ax.set_yticks([0])
        ax.set_yticklabels([label], fontsize=10)
        ax.set_xticks(range(MSG_LEN))
        ax.set_xticklabels([f"{int(v)}" for v in d[0]], fontsize=8)
 
    fig.suptitle("Esempio di cifratura/decifratura — singolo messaggio", fontsize=13, fontweight="bold")
    plt.colorbar(im, ax=axes.ravel().tolist(), shrink=0.6, label="Valore bit")
    plt.tight_layout()
    plt.show()