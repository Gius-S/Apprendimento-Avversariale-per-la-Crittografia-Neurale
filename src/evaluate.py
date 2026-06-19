import torch
from config import DEVICE, MSG_LEN, KEY_LEN, BATCH_SIZE


# UTILITY


def to_bits(tensor):
    """
        Function per convertire in bit: 
            Le reti lavorano nel continuo in (-1, +1), questa function li converte
            in {-1, +1} per confrontarli con i bit originali: valori >= 0 diventano +1, 
            valori < 0 diventano -1. Applicato elemento per elemento su tutto il tensore.
    """
    return torch.where(tensor >= 0, torch.ones_like(tensor), -torch.ones_like(tensor))


def bit_errors(predicted, target):
    """
        Function per il confronto: 
            Confronta elemento per elemento i bit predetti con quelli originali. 
            Produce una matrice di True/False che .float() converte in 1.0/0.0 
            dove 1.0 significa bit sbagliato.
    """
    errors = (predicted != target).float()
    return errors.sum(dim=1).mean().item() #dim=1 somma sulle colonne, fa la media e estrae lo scalare



# VALUTAZIONE


def evaluate(alice, bob, eve, n_batches=10):
    """
        Function per valutare le performance di Bob ed Eve dopo il training.
        Esegue n_batches forward pass in modalità inference.
            alice:     rete di Alice (cifra)
            bob:       rete di Bob   (decifra con chiave)
            eve:       rete di Eve   (intercetta senza chiave)
            n_batches: numero di batch su cui mediare (default: 10)
    """
    alice.eval()
    bob.eval() 
    eve.eval()
    alice.to(DEVICE)
    bob.to(DEVICE)
    eve.to(DEVICE)

    total_bob_errors = 0.0
    total_eve_errors = 0.0

    with torch.no_grad():
        for _ in range(n_batches):
            P = torch.randint(0, 2, (BATCH_SIZE, MSG_LEN)).float() * 2 - 1
            K = torch.randint(0, 2, (BATCH_SIZE, KEY_LEN)).float() * 2 - 1
            P, K = P.to(DEVICE), K.to(DEVICE)

            # Forward pass
            C     = alice(torch.cat([P, K], dim=1))
            P_bob = bob(torch.cat([C, K], dim=1))
            P_eve = eve(C)

            P_bob_bits = to_bits(P_bob)
            P_eve_bits = to_bits(P_eve)

            total_bob_errors += bit_errors(P_bob_bits, P)
            total_eve_errors += bit_errors(P_eve_bits, P)

    # Medie su tutti i batch
    avg_bob_errors = total_bob_errors / n_batches
    avg_eve_errors = total_eve_errors / n_batches

    results = {
        "bob_bit_errors":  avg_bob_errors,
        "eve_bit_errors":  avg_eve_errors,
        "bob_accuracy":    1.0 - avg_bob_errors / MSG_LEN,
        "eve_accuracy":    1.0 - avg_eve_errors / MSG_LEN,
        "random_baseline": MSG_LEN / 2,     # Bit errati attesi
    }

    return results


def print_report(results):
    print("=" * 45)
    print("         RISULTATI DELLA VALUTAZIONE")
    print("=" * 45)
    print(f"  Bob  — Bit errati:  {results['bob_bit_errors']:.2f} / {MSG_LEN}")
    print(f"  Bob  — Accuratezza: {results['bob_accuracy']*100:.1f}%")
    print("-" * 45)
    print(f"  Eve  — Bit errati:  {results['eve_bit_errors']:.2f} / {MSG_LEN}")
    print(f"  Eve  — Accuratezza: {results['eve_accuracy']*100:.1f}%")
    print("-" * 45)
    print(f"  Baseline casuale:   {results['random_baseline']:.2f} bit errati")
    print("=" * 45)

    # Verdetto finale
    if results["bob_bit_errors"] < 1.0 and results["eve_bit_errors"] >= results["random_baseline"] * 0.9:
        print("\n  ✅ Successo: Bob decifra correttamente, Eve non impara nulla.")
    elif results["bob_bit_errors"] < 1.0:
        print("\n  ⚠️  Bob decifra bene, ma Eve sta ancora imparando qualcosa.")
    else:
        print("\n  ❌ Il training non ha raggiunto la convergenza.")