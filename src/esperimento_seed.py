from config import MSG_LEN, ROBUSTNESS_STEPS, DEVICE
from models import build_agents
from train import train, retrain_eve_robustness, set_seed
from evaluate import evaluate
from plot import plot_seed_curves, plot_seed_results

if __name__ == "__main__":
    all_histories = {}
    all_results = {}

    for seed_val in [42, 100, 123, 500, 999]:
        for arch in ["mlp", "conv"]:
            print(f"\n\n{'='*50}")
            print(f" SEED: {seed_val} | ARCH: {arch.upper()}")
            print(f"{'='*50}")

            set_seed(seed_val)
            alice, bob, eve = build_agents(arch=arch)

            history = train(alice, bob, eve, arch_label=f"{arch.upper()}-Seed{seed_val}")

            _, _, eve_fresh = build_agents(arch=arch)
            eve_fresh.to(DEVICE)
            retrain_eve_robustness(alice, eve_fresh, steps=ROBUSTNESS_STEPS)

            res = evaluate(alice, bob, eve_fresh)
            print(f"--> Bob:                  {res['bob_bit_errors']:.2f} bit errati")
            print(f"--> Eve (robustezza):     {res['eve_bit_errors']:.2f} bit errati")

            # Salva history e risultati separati per arch
            key = (seed_val, arch)
            all_histories[key] = history
            all_results[key] = res

    # Genera i grafici dopo che tutti i run sono completati
    plot_seed_curves(all_histories)
    plot_seed_results(all_results)
