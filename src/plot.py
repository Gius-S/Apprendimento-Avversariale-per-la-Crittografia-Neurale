import numpy as np
import matplotlib.pyplot as plt
 
from config import MSG_LEN


def plot_training(history_conv):
    """Genera la curva di training singola (Figura 1)"""
    epochs = range(1, len(history_conv["bob"]) + 1)
    fig, ax = plt.subplots(figsize=(8, 5))
 
    ax.plot(epochs, history_conv["bob"], label="Bit errati Bob", color="steelblue", linewidth=2)
    ax.plot(epochs, history_conv["eve"], label="Bit errati Eve", color="tomato", linewidth=2)
    
    ax.axhline(y=8.0, color="gray", linestyle="--", linewidth=1.2, label="Baseline casuale (8.0 bit)")
 
    ax.set_xlabel("Epoche", fontsize=12)
    ax.set_ylabel("Bit errati", fontsize=12)
    ax.set_title("Dinamica di Addestramento (Conv1d - Seed 42)", fontsize=13, fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)
 
    plt.tight_layout()
    plt.show() 


def plot_loss_comparison():
    N_half = MSG_LEN / 2.0
    eve_bits_wrong = np.linspace(0.0, MSG_LEN, 400)
    loss_bob_fixed = 0.0

    adversarial_quadratic = loss_bob_fixed + ((N_half - eve_bits_wrong) ** 2) / (N_half ** 2)
    adversarial_linear    = loss_bob_fixed - (eve_bits_wrong / N_half)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(
        "Confronto funzioni di loss avversariale\n"
        r"(con $\mathcal{L}_{Bob}$ fissa = 0, al variare dei bit errati di Eve)",
        fontsize=13, fontweight="bold"
    )

    # loss quadratica
    ax = axes[0]
    ax.plot(eve_bits_wrong, adversarial_quadratic, color="steelblue", linewidth=2.5)
    ax.axvline(x=N_half, color="gray", linestyle="--", linewidth=1.2, label=f"Eve = baseline ({N_half} bit)")
    ax.axhline(y=0.0, color="gray", linestyle=":",  linewidth=1.0)
    ax.scatter([N_half], [0.0], color="steelblue", zorder=5, s=60)
    ax.set_title(r"$\mathcal{L}_{AB} = \mathcal{L}_{Bob} + \frac{(N/2 - Eve_{bits})^2}{(N/2)^2}$", fontsize=12)
    ax.set_xlabel("Eve: bit errati")
    ax.set_ylabel(r"$\mathcal{L}_{AB}$ (contributo avversariale)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-0.2, 1.5)

    # loss lineare
    ax = axes[1]
    ax.plot(eve_bits_wrong, adversarial_linear, color="tomato", linewidth=2.5)
    ax.axvline(x=N_half, color="gray", linestyle="--", linewidth=1.2, label=f"Eve = baseline ({N_half} bit)")
    ax.axhline(y=0.0, color="gray", linestyle=":",  linewidth=1.0)
    ax.scatter([N_half], [-1.0], color="tomato", zorder=5, s=60)
    ax.set_title(r"$\mathcal{L}_{AB} = \mathcal{L}_{Bob} - \frac{Eve_{bits}}{N/2}$", fontsize=12)
    ax.set_xlabel("Eve: bit errati")
    ax.set_ylabel(r"$\mathcal{L}_{AB}$ (contributo avversariale)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-2.5, 0.5)

    plt.tight_layout()
    plt.show()


def plot_arch_comparison(history_mlp, history_conv, results_mlp, results_conv):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Confronto Architetture: MLP vs Conv1d", fontsize=14, fontweight="bold")

    # Pannello Sx: loss
    epochs = range(1, len(history_mlp["bob"]) + 1)
    axes[0].plot(epochs, history_mlp["eve"], color="tomato", linewidth=2, linestyle="-", label="Eve (MLP)")
    axes[0].plot(epochs, history_conv["eve"], color="tomato", linewidth=2, linestyle="--", label="Eve (Conv)")
    axes[0].plot(epochs, history_mlp["bob"], color="steelblue", linewidth=2, linestyle="-", label="Bob (MLP)")
    axes[0].plot(epochs, history_conv["bob"], color="steelblue", linewidth=2, linestyle="--", label="Bob (Conv)")
    axes[0].axhline(y=8.0, color="gray", linestyle=":", linewidth=1.2, label="Baseline")
    axes[0].set_xlabel("Epoche")
    axes[0].set_ylabel("Bit errati")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Pannello Dx: Bar chart finale
    x = np.arange(3)
    width = 0.35
    vals_mlp = [results_mlp["bob_bit_errors"], results_mlp["eve_bit_errors"], results_mlp["random_baseline"]]
    vals_conv = [results_conv["bob_bit_errors"], results_conv["eve_bit_errors"], results_conv["random_baseline"]]
    
    axes[1].bar(x - width/2, vals_mlp, width, label="MLP", color=["steelblue", "tomato", "lightgray"], edgecolor="black")
    axes[1].bar(x + width/2, vals_conv, width, label="Conv", color=["steelblue", "tomato", "lightgray"], edgecolor="black", alpha=0.6, hatch="//")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["Bob", "Eve", "Baseline"])
    axes[1].set_ylabel("Bit errati finali")
    axes[1].legend(["MLP", "Conv1d"])
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.show()


def plot_seed_curves(all_histories):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Curve di Training per Seed", fontweight="bold")

    colors = ["steelblue", "tomato", "green", "orange", "purple"]
    seeds  = [42, 100, 123, 500, 999]

    for ax, arch, title in zip(axes, ["mlp", "conv"], ["MLP", "Conv"]):
        for seed, color in zip(seeds, colors):
            history = all_histories[(seed, arch)]
            epochs  = range(1, len(history["bob"]) + 1)
            ax.plot(epochs, history["eve"], color=color, linewidth=1.5, label=f"Seed {seed}")

        ax.axhline(y=MSG_LEN / 2, color="gray", linestyle="--", linewidth=1.2, label="Baseline casuale")
        ax.set_xlabel("Epoche")
        ax.set_ylabel("Bit errati Eve")
        ax.set_title(f"Errore Eve — {title}")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, MSG_LEN / 2 + 1)

    plt.tight_layout()
    plt.show()  

def plot_seed_results(all_results):
    seeds  = [42, 100, 123, 500, 999]
    bob_mlp  = [all_results[(s, "mlp")]["bob_bit_errors"] for s in seeds]
    eve_mlp  = [all_results[(s, "mlp")]["eve_bit_errors"] for s in seeds]
    bob_conv = [all_results[(s, "conv")]["bob_bit_errors"] for s in seeds]
    eve_conv = [all_results[(s, "conv")]["eve_bit_errors"] for s in seeds]

    x     = range(len(seeds))
    width = 0.2

    fig, ax = plt.subplots(figsize=(12, 5))

    b1 = ax.bar([i - 1.5*width for i in x], bob_mlp,  width, label="Bob MLP",  color="steelblue", alpha=0.9)
    b2 = ax.bar([i - 0.5*width for i in x], eve_mlp,  width, label="Eve MLP (robustezza)",  color="tomato", alpha=0.9)
    b3 = ax.bar([i + 0.5*width for i in x], bob_conv, width, label="Bob Conv", color="steelblue", alpha=0.5, hatch="//")
    b4 = ax.bar([i + 1.5*width for i in x], eve_conv, width, label="Eve Conv (robustezza)", color="tomato", alpha=0.5, hatch="//")

    ax.axhline(y=MSG_LEN / 2, color="gray", linestyle="--", label="Baseline casuale (8 bit)")
    ax.axhline(y=6.0, color="orange", linestyle=":", label="Soglia robustezza paper (6 bit)")

    for bars in [b1, b2, b3, b4]:
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.1,
                    f"{bar.get_height():.2f}",
                    ha="center", fontsize=7, fontweight="bold")

    ax.set_xticks(list(x))
    ax.set_xticklabels([f"Seed {s}" for s in seeds])
    ax.set_ylabel("Bit errati (media)")
    ax.set_ylim(0, MSG_LEN / 2 + 1)
    ax.set_title("Risultati Finali per Seed — MLP vs Conv", fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.show()  