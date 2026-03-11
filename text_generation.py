import os
import logging
import warnings
from absl import logging as absl_logging

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
warnings.filterwarnings("ignore", category=UserWarning, module="keras")
absl_logging.set_verbosity(absl_logging.ERROR)
absl_logging.set_stderrthreshold("error")
logging.getLogger("tensorflow").setLevel(logging.ERROR)

from tensorflow.keras.preprocessing.sequence import pad_sequences

from tokenization import tokenizer
from sequence_preparation import max_sequence_len
from train_model import model


def generate_text(seed_text, next_words, model, max_sequence_len):
    for _ in range(next_words):
        token_list = tokenizer.texts_to_sequences([seed_text])[0]
        token_list = pad_sequences(
            [token_list], maxlen=max_sequence_len - 1, padding='pre'
        )
        predicted = model.predict(token_list, verbose=0)
        predicted_index = predicted.argmax(axis=-1)[0]

        output_word = ""
        for word, index in tokenizer.word_index.items():
            if index == predicted_index:
                output_word = word
                break

        if not output_word:
            break

        seed_text += " " + output_word

    return seed_text.title()
