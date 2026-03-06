import numpy as np
import pandas as pd
from keras.layers import GRU, MultiHeadAttention, Input, Flatten, Bidirectional, LSTM, Dense
from Sub_Functions.Evaluate import main_est_parameters
from keras.models import Model
from keras.optimizers import Adam


def GRU_ATT(x_train, x_test, y_train, y_test, epochs, DB, save="False"):
    num_classes = len(np.unique(y_train))
    x_train = np.expand_dims(x_train, axis=2)
    x_test = np.expand_dims(x_test, axis=2)

    inputs = Input(shape=(x_train.shape[1:]))

    x = GRU(units=32, activation="relu", return_sequences=True)(inputs)
    x = GRU(units=64, activation="relu", return_sequences=True)(x)
    x = MultiHeadAttention(num_heads=2, key_dim=64)(x)
    x = Flatten()(x)
    x = Dense(units=64, activation="relu")(x)
    x = Dense(units=32, activation="relu")(x)
    x = Dense(units=16, activation="relu")(x)
    output = Dense(num_classes, activation="softmax")(x)

    model = Model(inputs, output)

    model.compile(optimizer=Adam(learning_rate=0.001), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(x_train, y_train, batch_size=32, epochs=epochs)

    pred = model.predict(x_test)

    pred = np.argmax(pred, axis=1)

    metrics = main_est_parameters(y_test, pred)

    return metrics
