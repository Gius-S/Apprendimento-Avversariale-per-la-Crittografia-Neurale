import torch
from config import DEVICE, MSG_LEN, KEY_LEN

def avalanche_analysis(alice, n_samples=1000):
    """
    Misura l'effetto valanga (Avalanche Effect) sul ciphertext di Alice.
    Per ogni bit di P e di K, esegue un flip e misura
    quanti elementi continui di C cambiano oltre la soglia determinata.
    """
    alice.eval()
    threshold = 0.01  # Soglia per la micro-perturbazione

    p_avalanche = torch.zeros(MSG_LEN)   
    k_avalanche = torch.zeros(MSG_LEN)   

    with torch.no_grad():
        for _ in range(n_samples):
            P = (torch.randint(0, 2, (1, MSG_LEN)).float() * 2 - 1).to(DEVICE)
            K = (torch.randint(0, 2, (1, KEY_LEN)).float() * 2 - 1).to(DEVICE)

            C_orig = alice(torch.cat([P, K], dim=1))

            # Effetto valanga: Flip di ogni bit di P
            for i in range(MSG_LEN):
                P_flip = P.clone()
                P_flip[0, i] *= -1
                C_flip = alice(torch.cat([P_flip, K], dim=1))
                delta = (C_flip - C_orig).abs().squeeze()
                p_avalanche[i] += (delta > threshold).float().sum().item()

            # Effetto valanga: Flip di ogni bit di K
            for i in range(KEY_LEN):
                K_flip = K.clone()
                K_flip[0, i] *= -1
                C_flip = alice(torch.cat([P, K_flip], dim=1))
                delta = (C_flip - C_orig).abs().squeeze()
                k_avalanche[i] += (delta > threshold).float().sum().item()

    # Media su tutti i campioni
    p_avalanche /= n_samples
    k_avalanche /= n_samples

    print("\n" + "=" * 55)
    print("         ANALISI DELL'EFFETTO VALANGA")
    print("=" * 55)
    print(f"  Flip bit Plaintext → elementi C modificati (media): {p_avalanche.mean():.2f} / {MSG_LEN}")
    print(f"  Flip bit Chiave    → elementi C modificati (media): {k_avalanche.mean():.2f} / {MSG_LEN}")
    print(f"  (Baseline crittografica ideale: {MSG_LEN/2:.1f} elementi modificati)")
    print("=" * 55 + "\n")

    return p_avalanche, k_avalanche