import keras.optimizers
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import pickle
from sklearn.preprocessing import OneHotEncoder

import pandas as pd
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)

data = pd.read_csv('Churn_Modelling.csv')
data = data.drop(['RowNumber', 'CustomerId', 'Surname'], axis=1)

label_encoder_gender = LabelEncoder()
data['Gender'] = label_encoder_gender.fit_transform(data['Gender'])

onehot_encoder_geo = OneHotEncoder(sparse_output=False)
geo_encoder = onehot_encoder_geo.fit_transform(data[['Geography']])

geo_encoder_df = pd.DataFrame(
    geo_encoder,
    columns=onehot_encoder_geo.get_feature_names_out(['Geography'])
)
data = pd.concat([data.drop('Geography', axis=1), geo_encoder_df], axis=1)

with open('lebel_encoder_gender.pkl', 'wb') as file:
    pickle.dump(label_encoder_gender, file)

with open('onehot_encoder_geo.pkl', 'wb') as file:
    pickle.dump(onehot_encoder_geo, file)


x = data.drop('Exited', axis=1)
y = data['Exited']


x_train,x_test, y_train, y_test = train_test_split(x,y,test_size=0.2, random_state=42)

scalar = StandardScaler()
x_train = scalar.fit_transform(x_train)
x_test = scalar.transform(x_test)

with open('scaler.pkl', 'wb') as file:
    pickle.dump(scalar, file)



import tensorflow as tf
from keras.models import Sequential
from keras.layers import Dense, Input
from keras.callbacks import EarlyStopping, TensorBoard
import datetime


model = Sequential([
    Dense(64, activation='relu', input_shape=(x_train.shape[1],)),
    Dense(32, activation='relu'),
    Dense(1, activation='sigmoid')
])

opt = keras.optimizers.Adam(learning_rate=0.01)
loss = keras.losses.BinaryCrossentropy()


model.compile(optimizer=opt, loss='binary_crossentropy', metrics=['accuracy'])

log_dir = 'logs/fit/' + datetime.datetime.now().strftime('%y%m%d-%H%M%S')
tensorflow_callback = TensorBoard(log_dir=log_dir, histogram_freq=1)

early_stopping_callback = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

history = model.fit(
    x_train, y_train, validation_data=[x_test, y_test], epochs=100,
    callbacks=[tensorflow_callback, early_stopping_callback]
)

model.save('model.h5')

