import os
import torch
import torch.nn as nn
import torch.optim as optm
import random
import numpy as np

from config import (
    DEVICE,
    MSG_LEN, KEY_LEN,
    BATCH_SIZE, NUM_EPOCHS, NUM_ITERATIONS,
    LEARNING_RATE, LEARNING_RATE_EVE,
    SAVE_DIR,
    ALICE_WEIGHTS, BOB_WEIGHTS, EVE_WEIGHTS,
    ALICE_CONV_WEIGHTS, BOB_CONV_WEIGHTS, EVE_CONV_WEIGHTS,
)


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def generate_batch():
    """
    Genera un batch casuale di messaggi P e chiavi K in {-1, +1}.
    Non avendo un dataset fisso, i dati vengono generati al momento.
    """
    P = torch.randint(0, 2, (BATCH_SIZE, MSG_LEN)).float() * 2 - 1
    K = torch.randint(0, 2, (BATCH_SIZE, KEY_LEN)).float() * 2 - 1
    return P.to(DEVICE), K.to(DEVICE)


def train_eve_step(alice, eve, opt_eve):
    """
    Step di training per Eve.
    Eve osserva solo il ciphertext C e cerca di ricostruire P senza la chiave K.
    """
    P, K = generate_batch()
    opt_eve.zero_grad()

    # .detach() esclude Alice dal grafo computazionale di Eve:
    # l'aggiornamento di Eve non deve influenzare Alice.
    C = alice(torch.cat([P, K], dim=1)).detach()
    P_eve = eve(C)

    # Calcoliamo la distanza L1 scalata per rappresentare i "bit sbagliati"
    eve_bits_wrong = torch.sum(torch.abs(P - P_eve) / 2.0, dim=1).mean()
    
    # Eve vuole minimizzare il numero di bit sbagliati
    loss_eve = eve_bits_wrong
    loss_eve.backward()
    
    torch.nn.utils.clip_grad_norm_(eve.parameters(), max_norm=1.0)
    opt_eve.step()
    
    return eve_bits_wrong.item()


def train_alice_bob_step(alice, bob, eve, opt_alice_bob):
    """
    Step di training per Alice e Bob.
    Implementa la loss quadratica.
    """
    P, K = generate_batch()
    opt_alice_bob.zero_grad()

    # Cifratura e decifratura
    C     = alice(torch.cat([P, K], dim=1))
    P_bob = bob(torch.cat([C, K], dim=1))

    P_eve = eve(C)

    # Calcolo "bit sbagliati" equivalenti (da 0 a MSG_LEN)
    bob_bits_wrong = torch.sum(torch.abs(P - P_bob) / 2.0, dim=1).mean()
    eve_bits_wrong = torch.sum(torch.abs(P - P_eve) / 2.0, dim=1).mean()

    N_half = MSG_LEN / 2.0
    eve_loss_term = ((N_half - eve_bits_wrong) ** 2) / (N_half ** 2)

    # Alice e Bob minimizzano l'errore di Bob e la penalità quadratica su Eve
    loss_alice_bob = bob_bits_wrong + eve_loss_term

    loss_alice_bob.backward()
    
    torch.nn.utils.clip_grad_norm_(list(alice.parameters()) + list(bob.parameters()), max_norm=1.0)
    opt_alice_bob.step()

    return bob_bits_wrong.item(), eve_bits_wrong.item()


def train(alice, bob, eve, arch_label: str = ""):
    """
    Loop di training avversariale completo.
    """

    alice.to(DEVICE)
    bob.to(DEVICE)
    eve.to(DEVICE)

    opt_alice_bob = optm.Adam(
        list(alice.parameters()) + list(bob.parameters()),
        lr=LEARNING_RATE
    )
    opt_eve = optm.Adam(eve.parameters(), lr=LEARNING_RATE_EVE)

    history = {"bob": [], "eve": []}

    label = f" [{arch_label}]" if arch_label else ""
    print(f"Training avversariale avviato su: {DEVICE}{label}")
    print(f"Epoche: {NUM_EPOCHS} | Iterazioni/epoca: {NUM_ITERATIONS} | Batch: {BATCH_SIZE}\n")

    for epoch in range(NUM_EPOCHS):
        err_bob_accum = 0.0
        err_eve_accum = 0.0

        for _ in range(NUM_ITERATIONS):
            # Eve si aggiorna 2 volte per iterazione
            train_eve_step(alice, eve, opt_eve)
            train_eve_step(alice, eve, opt_eve)

            # Alice e Bob si aggiornano 1 volta
            loss_bob, loss_eve = train_alice_bob_step(
                alice, bob, eve, opt_alice_bob
            )
            err_bob_accum += loss_bob
            err_eve_accum += loss_eve

        avg_bob = err_bob_accum / NUM_ITERATIONS
        avg_eve = err_eve_accum / NUM_ITERATIONS

        history["bob"].append(avg_bob)
        history["eve"].append(avg_eve)

        if (epoch + 1) % 10 == 0:
            print(
                f"Epoca {epoch+1:3d}/{NUM_EPOCHS}{label} | "
                f"Bob Error (bits): {avg_bob:.4f} | "
                f"Eve Error (bits): {avg_eve:.4f}"
            )

    print("\nTraining completato.")
    return history


def retrain_eve_robustness(alice, eve, steps=25000):
    """
    Test di robustezza post-training: addestra una nuova Eve da zero
    cercando di violare la cifratura di una Alice ormai 'congelata'.
    """
    alice.eval()
    eve.train()

    opt_eve = optm.Adam(eve.parameters(), lr=LEARNING_RATE_EVE)

    for step in range(1, steps + 1):
        P, K = generate_batch()
        opt_eve.zero_grad()

        # Cifratura da parte di Alice 
        with torch.no_grad():
            C = alice(torch.cat([P, K], dim=1))

        # Eve tenta di ricostruire P
        P_eve = eve(C)

        # Loss di Eve: minimizzare i bit sbagliati
        eve_bits_wrong = torch.sum(torch.abs(P - P_eve) / 2.0, dim=1).mean()
        loss_eve = eve_bits_wrong

        loss_eve.backward()
        torch.nn.utils.clip_grad_norm_(eve.parameters(), max_norm=1.0)
        opt_eve.step()

        # Stampa i progressi ogni 5000 step
        if step % 5000 == 0 or step == steps:
            print(f"    Step {step:5d}/{steps} | Loss Eve: {loss_eve.item():.4f} bit errati")


def save_weights(alice, bob, eve):
    """Salva i pesi dei tre agenti MLP nella cartella SAVE_DIR."""
    os.makedirs(SAVE_DIR, exist_ok=True)
    torch.save(alice.state_dict(), os.path.join(SAVE_DIR, ALICE_WEIGHTS))
    torch.save(bob.state_dict(),   os.path.join(SAVE_DIR, BOB_WEIGHTS))
    torch.save(eve.state_dict(),   os.path.join(SAVE_DIR, EVE_WEIGHTS))


def load_weights(alice, bob, eve):
    """
    Carica i pesi MLP salvati nella cartella SAVE_DIR.
    """
    alice.load_state_dict(torch.load(os.path.join(SAVE_DIR, ALICE_WEIGHTS), map_location=DEVICE))
    bob.load_state_dict(  torch.load(os.path.join(SAVE_DIR, BOB_WEIGHTS),   map_location=DEVICE))
    eve.load_state_dict(  torch.load(os.path.join(SAVE_DIR, EVE_WEIGHTS),   map_location=DEVICE))
    print(f"Pesi MLP caricati da '{SAVE_DIR}/'")



def save_weights_conv(alice, bob, eve):
    """Salva i pesi dei tre agenti Conv nella cartella SAVE_DIR."""
    os.makedirs(SAVE_DIR, exist_ok=True)
    torch.save(alice.state_dict(), os.path.join(SAVE_DIR, ALICE_CONV_WEIGHTS))
    torch.save(bob.state_dict(),   os.path.join(SAVE_DIR, BOB_CONV_WEIGHTS))
    torch.save(eve.state_dict(),   os.path.join(SAVE_DIR, EVE_CONV_WEIGHTS))


def load_weights_conv(alice, bob, eve):
    """
    Carica i pesi Conv salvati dalla cartella SAVE_DIR.
    """
    alice.load_state_dict(torch.load(os.path.join(SAVE_DIR, ALICE_CONV_WEIGHTS), map_location=DEVICE))
    bob.load_state_dict(  torch.load(os.path.join(SAVE_DIR, BOB_CONV_WEIGHTS),   map_location=DEVICE))
    eve.load_state_dict(  torch.load(os.path.join(SAVE_DIR, EVE_CONV_WEIGHTS),   map_location=DEVICE))
    print(f"Pesi Conv caricati da '{SAVE_DIR}/'")