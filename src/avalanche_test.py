from models import build_agents
from train import train, set_seed, save_weights_conv, save_weights 
from diagnostica import avalanche_analysis

if __name__ == "__main__":
  # Scegli il seed che vuoi usare per il confronto
  SEED = 123       
  set_seed(SEED)

  agents_by_arch = {}

  for arch in ["mlp", "conv"]:
      print(f"\n=== Addestramento {arch.upper()} (seed={SEED}) ===")
      alice, bob, eve = build_agents(arch=arch)
      train(alice, bob, eve, arch_label=f"{arch.upper()}-Seed{SEED}")

          # Salviamo i pesi così possiamo riutilizzarli senza ri‑addestrare
      if arch == "conv":
          save_weights_conv(alice, bob, eve)   
      else:
          save_weights(alice, bob, eve)         

      agents_by_arch[arch] = (alice, bob, eve)

  print("\n=== Risultati Avalanche Effect (τ = 0.01) ===")

  for arch, (alice, _, _) in agents_by_arch.items():
      print(f"\n--- Architettura: {arch.upper()} ---")
      avalanche_analysis(alice)   


      