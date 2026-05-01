import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt
import glob

# ============================================================
# STEP 1: LOAD AND PREPARE DATA
# ============================================================

# load all txt files and combine them
text = ""
for filepath in glob.glob('/content/*.txt'):
    with open(filepath, 'r', encoding='utf-8') as f:
        text += f.read().lower()
        text += "\n"

# clean text - only keep normal readable characters
allowed_chars = "abcdefghijklmnopqrstuvwxyz0123456789 .,;:!?'-\"\n"
clean_text = ""
for c in text:
    if c in allowed_chars:
        clean_text += c
text = clean_text

print(f"Total characters: {len(text)}")

# get every unique character in the text
chars = sorted(set(text))
print(f"Unique characters: {len(chars)}")

# create a dictionary mapping each character to a number
char_to_idx = {}
for i, c in enumerate(chars):
    char_to_idx[c] = i

# create a dictionary mapping each number back to a character
idx_to_char = {}
for i, c in enumerate(chars):
    idx_to_char[i] = c

# hyperparameters
VOCAB_SIZE = len(chars)
SEQ_LENGTH = 100
EMBED_DIM = 64
NUM_HEADS = 4
FF_DIM = 128
BATCH_SIZE = 64
EPOCHS = 20

# convert entire text to a list of numbers
text_as_int = []
for c in text:
    text_as_int.append(char_to_idx[c])
text_as_int = np.array(text_as_int)

# create input sequences and target characters
# each input is 100 characters, target is the next character after those 100
X = []
y = []

for i in range(len(text_as_int) - SEQ_LENGTH):
    input_seq = text_as_int[i : i + SEQ_LENGTH]
    target_char = text_as_int[i + SEQ_LENGTH]
    X.append(input_seq)
    y.append(target_char)

X = np.array(X)
y = np.array(y)

print(f"Training samples: {len(X)}")

# ============================================================
# STEP 2: BUILD TRANSFORMER MODEL
# ============================================================

def build_transformer(vocab_size, seq_length, embed_dim, num_heads, ff_dim):
    inputs = keras.Input(shape=(seq_length,))

    # EMBEDDING LAYER
    # converts each character index into a vector of numbers
    x = layers.Embedding(vocab_size, embed_dim)(inputs)

    # POSITIONAL ENCODING
    # creates a list of position numbers 0, 1, 2, ... seq_length
    positions = tf.range(start=0, limit=seq_length, delta=1)
    # converts each position into a vector and adds it to the character embedding
    # this tells the model where each character is in the sequence
    position_embedding = layers.Embedding(seq_length, embed_dim)(positions)
    x = x + position_embedding

    # TRANSFORMER BLOCK 1
    # self attention - each character looks at every other character
    attention_output = layers.MultiHeadAttention(
        num_heads=num_heads,
        key_dim=embed_dim
    )(x, x)
    # add attention output to original input and normalize
    x = layers.LayerNormalization()(x + attention_output)
    # dropout to prevent overfitting
    x = layers.Dropout(0.1)(x)

    # feed forward network - two dense layers
    ff_output = layers.Dense(ff_dim, activation='relu')(x)
    ff_output = layers.Dense(embed_dim)(ff_output)
    # add feed forward output to previous and normalize
    x = layers.LayerNormalization()(x + ff_output)
    # dropout to prevent overfitting
    x = layers.Dropout(0.1)(x)

    # TRANSFORMER BLOCK 2
    # same structure as block 1 but learns different patterns
    attention_output = layers.MultiHeadAttention(
        num_heads=num_heads,
        key_dim=embed_dim
    )(x, x)
    x = layers.LayerNormalization()(x + attention_output)
    # dropout to prevent overfitting
    x = layers.Dropout(0.1)(x)

    ff_output = layers.Dense(ff_dim, activation='relu')(x)
    ff_output = layers.Dense(embed_dim)(ff_output)
    x = layers.LayerNormalization()(x + ff_output)
    # dropout to prevent overfitting
    x = layers.Dropout(0.1)(x)

    # OUTPUT
    # use only the last character position to predict the next character
    # this is better than averaging the whole sequence
    x = x[:, -1, :]

    # dense layer to learn from that vector
    x = layers.Dense(128, activation='relu')(x)
    # output layer - one probability per character in vocabulary
    outputs = layers.Dense(vocab_size, activation='softmax')(x)

    return keras.Model(inputs, outputs)

model = build_transformer(VOCAB_SIZE, SEQ_LENGTH, EMBED_DIM, NUM_HEADS, FF_DIM)

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ============================================================
# STEP 3: TRAIN
# ============================================================

# early stopping - stops training if val_loss stops improving
# patience=3 means stop if no improvement for 3 epochs in a row
# restore_best_weights means go back to the best version automatically
early_stop = keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=3,
    restore_best_weights=True
)

history = model.fit(
    X, y,
    batch_size=BATCH_SIZE,
    epochs=EPOCHS,
    validation_split=0.1,
    callbacks=[early_stop],
    verbose=1
)

# save model so you dont have to retrain every time
model.save("lovecraft_transformer.keras")

# ============================================================
# STEP 4: PLOT TRAINING HISTORY
# ============================================================

plt.figure(figsize=(12, 4))

# plot loss
plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='training loss')
plt.plot(history.history['val_loss'], label='validation loss')
plt.title('loss over epochs')
plt.xlabel('epoch')
plt.ylabel('loss')
plt.legend()

# plot accuracy
plt.subplot(1, 2, 2)
plt.plot(history.history['accuracy'], label='training accuracy')
plt.plot(history.history['val_accuracy'], label='validation accuracy')
plt.title('accuracy over epochs')
plt.xlabel('epoch')
plt.ylabel('accuracy')
plt.legend()

plt.tight_layout()
plt.savefig('training_history.png')
plt.show()

# ============================================================
# STEP 5: GENERATE TEXT
# ============================================================

def generate_text(model, start_string, length=500, temperature=1.0):

    # convert start string to list of character indices
    # skip any characters not in the vocabulary
    input_idx = []
    for c in start_string.lower():
        if c in char_to_idx:
            input_idx.append(char_to_idx[c])

    generated = start_string

    for _ in range(length):
        # take the last SEQ_LENGTH characters as input
        input_seq = input_idx[-SEQ_LENGTH:]

        # pad with zeros at the start if sequence is shorter than SEQ_LENGTH
        pad_amount = SEQ_LENGTH - len(input_seq)
        input_seq = np.pad(input_seq, (pad_amount, 0))

        # add batch dimension so model can process it
        input_seq = np.expand_dims(input_seq, 0)

        # get predictions for next character
        predictions = model.predict(input_seq, verbose=0)[0]

        # apply temperature to control randomness
        # add tiny number to avoid log(0) error
        predictions = np.log(predictions + 1e-8) / temperature
        predictions = np.exp(predictions)
        predictions = predictions / np.sum(predictions)

        # pick next character based on probabilities
        next_idx = np.random.choice(len(predictions), p=predictions)
        next_char = idx_to_char[next_idx]

        # add character to generated text and input sequence
        generated += next_char
        input_idx.append(next_idx)

    return generated

# generate with three temperatures as suggested
print("=== TEMPERATURE 0.8 (more predictable) ===")
print(generate_text(model, start_string="the ", length=300, temperature=0.8))

print("\n=== TEMPERATURE 1.0 (balanced) ===")
print(generate_text(model, start_string="the ", length=300, temperature=1.0))

print("\n=== TEMPERATURE 1.2 (more creative) ===")
print(generate_text(model, start_string="the ", length=300, temperature=1.2))