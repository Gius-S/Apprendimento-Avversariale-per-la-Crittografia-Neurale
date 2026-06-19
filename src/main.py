from models   import build_agents
from train    import train, save_weights, save_weights_conv, set_seed
from evaluate import evaluate, print_report
from plot     import plot_training, plot_arch_comparison

def main():

    set_seed(42)
    print("=" * 55)
    print("  FASE 1: Training architettura MLP (Linear + Tanh)")
    print("=" * 55)

    alice_mlp, bob_mlp, eve_mlp = build_agents(arch="mlp")

    # Esecuzione training e salvataggio pesi
    history_mlp = train(alice_mlp, bob_mlp, eve_mlp, arch_label="MLP")
    save_weights(alice_mlp, bob_mlp, eve_mlp)

    print("\nValutazione MLP in corso...")
    results_mlp = evaluate(alice_mlp, bob_mlp, eve_mlp)
    print_report(results_mlp)
    print("\n" + "=" * 55)
    print("  FASE 2: Training architettura Conv (FC + Conv1d)")
    print("=" * 55)

    set_seed(42)  
    alice_conv, bob_conv, eve_conv = build_agents(arch="conv")

    # Esecuzione training e salvataggio pesi
    history_conv = train(alice_conv, bob_conv, eve_conv, arch_label="Conv")
    save_weights_conv(alice_conv, bob_conv, eve_conv)

    print("\nValutazione Conv in corso...")
    results_conv = evaluate(alice_conv, bob_conv, eve_conv)
    print_report(results_conv)


    print("\n" + "=" * 55)
    print("  FASE 3: Generazione Grafici per il Report")
    print("=" * 55)
    
    # 1. Grafico della curva di training singola (per la Conv1d)
    plot_training(history_conv)
    
    # 2. Grafico comparativo aggregato: MLP vs Conv
    plot_arch_comparison(history_mlp, history_conv, results_mlp, results_conv)
    
    print("\n✅ Grafici generati con successo!")

if __name__ == "__main__":
    main()