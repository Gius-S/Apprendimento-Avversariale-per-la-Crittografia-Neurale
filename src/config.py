import torch

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

# Parametri dei messaggi
MSG_LEN = 16
KEY_LEN = 16

# Architettura Reti Neurali
HIDDEN_SIZE = 32

# Parametri di Training
BATCH_SIZE     = 4096
NUM_EPOCHS     = 250
NUM_ITERATIONS = 100
LEARNING_RATE     = 0.0008   
LEARNING_RATE_EVE = 0.0008    

# Parametri Test di Robustezza 
ROBUSTNESS_RETRAINS = 5        # Numero di Eve da testare
ROBUSTNESS_STEPS    = 25000    # Step di training per ogni Eve

# Salvataggio dei pesi (MLP)
SAVE_DIR      = "weights"
ALICE_WEIGHTS = "alice.pt"
BOB_WEIGHTS   = "bob.pt"
EVE_WEIGHTS   = "eve.pt"

# Salvataggio dei pesi (Conv)
ALICE_CONV_WEIGHTS = "alice_conv.pt"
BOB_CONV_WEIGHTS   = "bob_conv.pt"
EVE_CONV_WEIGHTS   = "eve_conv.pt"
