#!/usr/bin/env python
# coding: utf-8

# In[1]:


from google.colab import drive
drive.mount("/content/gdrive")

# In[4]:


#import all necessary libraries
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from glob import glob
from keras.models import Model
from keras.applications.vgg16 import VGG16, preprocess_input, decode_predictions
from keras import Input
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.utils import load_img, img_to_array
from keras.layers import Dense, Flatten
from tensorflow.keras.applications import ResNet101V2, ResNet50V2,ResNet152,ResNet101,InceptionResNetV2,MobileNet,DenseNet201,MobileNetV2,Xception,MobileNetV2,NASNetLarge,EfficientNetV2B0,ConvNeXtTiny
from keras.applications.inception_v3 import InceptionV3, preprocess_input

# In[5]:


IMAGE_SIZE = (220, 220)
BATCH_SIZE = 32
epochs = 10
classes = 2

# In[7]:


#generate the train and test data
train_datagen = ImageDataGenerator(rescale=1.0/255,
                               shear_range=0.5,
                                zoom_range=0.7,
                                   validation_split=0.2,
                                horizontal_flip=True,
                                vertical_flip=True)

#test_datagen = ImageDataGenerator(rescale=1.0/255)

train_generator = train_datagen.flow_from_directory('/content/gdrive/MyDrive/Pomegranate Diseases Dataset/Healthy',
                                               target_size = IMAGE_SIZE,
                                                batch_size=BATCH_SIZE,
                                                    color_mode='rgb', shuffle=False, subset='training',
                                               class_mode = 'categorical')
val_generator = train_datagen.flow_from_directory('/content/gdrive/MyDrive/Pomegranate Diseases Dataset/Healthy',
                                               target_size = IMAGE_SIZE,
                                             batch_size=BATCH_SIZE,
                                                  color_mode='rgb', shuffle=False, subset='validation',
                                               class_mode = 'categorical')

#val_generator = test_datagen.flow_from_directory('/content/gdrive/My Drive/PomegranateBDTest/',
#                                               target_size = IMAGE_SIZE,
#                                             batch_size=BATCH_SIZE,
#                                               class_mode = 'categorical')

# In[8]:


num_of_test_samples =600


# #1 VGG16

# In[9]:


#instantiate the VGG model
model_1 = VGG16(include_top=False, input_shape=(220, 220, 3))
# add new classifier layers
for layer in model_1.layers:
    layer.trainable=False
flat1 = Flatten()(model_1.layers[-1].output)
class1 = Dense(25, activation='relu')(flat1)
output = Dense(2, activation='softmax')(class1)
# define new model
model_1 = Model(inputs=model_1.inputs, outputs=output)
# summarize


# In[11]:


train_datagen=ImageDataGenerator(
    rescale=1/255,
    shear_range = 0.2,
    zoom_range = 0.2,
    horizontal_flip = True,
    #width_shift_range=0.1,
    #height_shift_range=0.1,
    vertical_flip=True,
    validation_split=0.2)

train_generator=train_datagen.flow_from_directory('/content/gdrive/MyDrive/Pomegranate Diseases Dataset/Healthy', target_size=(220,220), color_mode='rgb', shuffle=False, subset='training', batch_size=32, class_mode='categorical')
val_generator = train_datagen.flow_from_directory('/content/gdrive/MyDrive/Pomegranate Diseases Dataset/Healthy', target_size=(220,220), color_mode='rgb', shuffle=False, subset='validation', batch_size=32, class_mode='categorical')

model_1.compile(optimizer='Adam', loss='categorical_crossentropy', metrics=['accuracy'])

# In[12]:


print(train_generator.n)
print(train_generator.batch_size)

# In[13]:


print(val_generator.n)
print(val_generator.batch_size)

# In[14]:


model_1.compile(optimizer='Adam', loss='categorical_crossentropy', metrics=['accuracy'])

# In[17]:


step_size_train=train_generator.n//train_generator.batch_size
history = model_1.fit(train_generator, steps_per_epoch=step_size_train, epochs=30,  verbose=1, validation_data=val_generator)

# In[ ]:




# In[ ]:




# In[ ]:




# In[ ]:


#compile the model
model_1.compile(optimizer='adam', loss='categorical_crossentropy', metrics='accuracy')

# In[ ]:


history_1 = model_1.fit_generator(train_data, validation_data=test_data, epochs=50)

# In[ ]:


acc = history_1.history['accuracy']
val_acc = history_1.history['val_accuracy']

loss = history_1.history['loss']
val_loss = history_1.history['val_loss']

# In[ ]:


plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(range(epochs), acc, label='Training Accuracy')
plt.plot(range(epochs), val_acc, label='Validation Accuracy')
plt.legend(loc='lower right')
plt.title('Training and Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')

plt.subplot(1, 2, 2)
plt.plot(range(epochs), loss, label='Training Loss')
plt.plot(range(epochs), val_loss, label='Validation Loss')
plt.legend(loc='upper right')
plt.title('Training and Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.show()


# In[ ]:


print("Calculating Model Accuracy for Training")
scores = model_1.evaluate(train_data)
print(f"Training Accuracy:{scores[1]*100}")

# In[ ]:


print("Calculating Model Accuracy for Testing")
scores = model_1.evaluate(test_data)
print(f"Testing Accuracy:{scores[1]*100}")

# In[ ]:




# In[ ]:


classes=["Abnormal","Normal"]

# In[ ]:


#load the image
my_image = load_img('/content/gdrive/My Drive/Normal.jpg', target_size=(220, 220))

#preprocess the image
my_image = img_to_array(my_image)
my_image = my_image.reshape((1, my_image.shape[0], my_image.shape[1], my_image.shape[2]))
my_image = preprocess_input(my_image)

#make the prediction
prediction = model_1.predict(my_image)
print(prediction)
val_preds= np.argmax(prediction, axis=1)

print(classes[val_preds[0]])


# In[ ]:


import sklearn.metrics as metrics
from sklearn.metrics import classification_report

y_pred = model_1.predict(test_data)
y_pred = np.argmax(y_pred, axis=1)

val_trues =  test_data.classes
#print(classification_report(val_trues, val_preds))
print(classification_report(y_pred, val_trues))

# #Classification report and Confusion Matrix

# In[ ]:




# In[ ]:


from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

# In[ ]:


#Confution Matrix and Classification Report
Y_pred = model_1.predict_generator(val_generator, val_generator.n // val_generator.batch_size+1)
y_pred = np.argmax(Y_pred, axis=1)


# In[ ]:


print(val_generator.classes)


# In[ ]:


print('Confusion Matrix')
print(confusion_matrix(val_generator.classes, y_pred))

# In[ ]:


print('Classification Report')
target_names = ['Bacterial_Blight','Healthy']
print(classification_report(val_generator.classes, y_pred, target_names=target_names))

# In[ ]:


import seaborn as sns
cm=confusion_matrix(val_generator.classes, y_pred)
sns.heatmap(cm, square=True, annot=True, cbar=False, cmap=plt.cm.Blues)
plt.xlabel('Predicted Values')
plt.ylabel('True Values')

# In[ ]:


import seaborn as sns
import matplotlib.pyplot as plt

ax= plt.subplot()
sns.heatmap(cm, annot=True, ax = ax); #annot=True to annotate cells

# labels, title and ticks
ax.set_xlabel('Predicted labels');ax.set_ylabel('True labels');
ax.set_title('Confusion Matrix');
ax.xaxis.set_ticklabels(['Bacterial_Blight','Healthy']); ax.yaxis.set_ticklabels(['Bacterial_Blight','Healthy'])

# In[ ]:


from sklearn.metrics import accuracy_score
results = confusion_matrix(val_generator.classes,y_pred)
print('Confusion Matrix :')
print(results)
print('Accuracy Score :',accuracy_score(val_generator.classes,y_pred))
print('Report : ')
print(classification_report(val_generator.classes,y_pred,target_names=target_names))

sns.heatmap(results/np.sum(results), annot=True,
            fmt='.2%', cmap='Blues')

# In[ ]:


import numpy as np
from sklearn import metrics
fpr, tpr, thresholds = metrics.roc_curve(val_generator.classes, y_pred, pos_label=1)
metrics.auc(fpr, tpr)

# In[ ]:


fig, ax = plt.subplots(figsize=(8,5))
ax.plot(fpr, tpr)
ax.plot(np.linspace(0, 1, 100),
         np.linspace(0, 1, 100),
         label='baseline',
         linestyle='--')
plt.title('Receiver Operating Characteristic Curve', fontsize=14)
plt.ylabel('Total Positive Rate', fontsize=12)
plt.xlabel('False Positive Rate', fontsize=12)
plt.legend(fontsize=12);

# In[ ]:




# In[ ]:




# In[ ]:




# In[ ]:




# In[ ]:




# In[ ]:




# In[ ]:




# In[ ]:




# In[ ]:




# In[ ]:




# In[ ]:




# In[ ]:




# In[ ]:




# In[ ]:




# In[ ]:




# In[ ]:




# In[ ]:




# In[ ]:




# In[ ]:




# #2 ResNet50V2

# In[ ]:


model_2 = ResNet50V2(include_top=False, input_shape=(220, 220, 3))

# add new classifier layers
for layer in model_2.layers:
    layer.trainable=False

flat1 = Flatten()(model_2.layers[-1].output)
class1 = Dense(25, activation='relu')(flat1)
output = Dense(2, activation='softmax')(class1)
# define new model
model_2 = Model(inputs=model_2.inputs, outputs=output)
# summarize
model_2.summary()

# In[ ]:


model_2.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# In[ ]:


history_2 = model_2.fit(train_data, validation_data = test_data, epochs=50)

# In[ ]:


acc = history_2.history['accuracy']
val_acc = history_2.history['val_accuracy']

loss = history_2.history['loss']
val_loss = history_2.history['val_loss']

# In[ ]:


plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(range(epochs), acc, label='Training Accuracy')
plt.plot(range(epochs), val_acc, label='Validation Accuracy')
plt.legend(loc='lower right')
plt.title('Training and Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')

plt.subplot(1, 2, 2)
plt.plot(range(epochs), loss, label='Training Loss')
plt.plot(range(epochs), val_loss, label='Validation Loss')
plt.legend(loc='upper right')
plt.title('Training and Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.show()

# In[ ]:


print("Calculating Model Accuracy for Training")
scores = model_2.evaluate(train_data)
print(f"Training Accuracy:{scores[1]*100}")

# In[ ]:


print("Calculating Model Accuracy for Testing")
scores = model_2.evaluate(test_data)
print(f"Testing Accuracy:{scores[1]*100}")

# In[ ]:


classes=["Abnormal","Normal"]

# In[ ]:


#load the image
my_image = load_img('/content/gdrive/My Drive/Normal.jpg', target_size=(220, 220))

#preprocess the image
my_image = img_to_array(my_image)
my_image = my_image.reshape((1, my_image.shape[0], my_image.shape[1], my_image.shape[2]))
my_image = preprocess_input(my_image)

#make the prediction
prediction = model_2.predict(my_image)
print(prediction)

val_preds= np.argmax(prediction, axis=1)

print(classes[val_preds[0]])


# In[ ]:


import sklearn.metrics as metrics
from sklearn.metrics import classification_report

y_pred = model_2.predict(test_data)
val_preds = np.argmax(y_pred, axis=1)

val_trues =  test_data.classes
print(classification_report(val_trues, val_preds))

# In[ ]:




# #3 InceptionV3

# In[ ]:


model_3 = InceptionV3(include_top=False,input_shape=(220,220, 3))
# add new classifier layers
for layer in model_3.layers:
    layer.trainable=False
flat1 = Flatten()(model_3.layers[-1].output)
class1 = Dense(25, activation='relu')(flat1)
output = Dense(2, activation='softmax')(class1)
# define new model
model_3 = Model(inputs=model_3.inputs, outputs=output)
# summarize
model_3.summary()

# In[ ]:


model_3.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# In[ ]:


history_3 = model_3.fit(train_data, validation_data = test_data, epochs=50)

# In[ ]:


acc = history_3.history['accuracy']
val_acc = history_3.history['val_accuracy']

loss = history_3.history['loss']
val_loss = history_3.history['val_loss']

# In[ ]:


plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(range(epochs), acc, label='Training Accuracy')
plt.plot(range(epochs), val_acc, label='Validation Accuracy')
plt.legend(loc='lower right')
plt.title('Training and Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')

plt.subplot(1, 2, 2)
plt.plot(range(epochs), loss, label='Training Loss')
plt.plot(range(epochs), val_loss, label='Validation Loss')
plt.legend(loc='upper right')
plt.title('Training and Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.show()

# In[ ]:


print("Calculating Model Accuracy for Training")
scores = model_3.evaluate(train_data)
print(f"Training Accuracy:{scores[1]*100}")

# In[ ]:


print("Calculating Model Accuracy for Testing")
scores = model_3.evaluate(test_data)
print(f"Testing Accuracy:{scores[1]*100}")

# In[ ]:


classes=["Abnormal","Normal"]

# In[ ]:


#load the image
my_image = load_img('/content/gdrive/My Drive/Abnormal.jpg', target_size=(220, 220))

#preprocess the image
my_image = img_to_array(my_image)
my_image = my_image.reshape((1, my_image.shape[0], my_image.shape[1], my_image.shape[2]))
my_image = preprocess_input(my_image)

#make the prediction
prediction = model_3.predict(my_image)
print(prediction)

val_preds= np.argmax(prediction, axis=1)

print(classes[val_preds[0]])

# In[ ]:


import sklearn.metrics as metrics
from sklearn.metrics import classification_report

y_pred = model_3.predict(test_data)
val_preds = np.argmax(y_pred, axis=1)

val_trues =  test_data.classes
print(classification_report(val_trues, val_preds))

# In[ ]:




# #4 DenseNet201

# In[ ]:


model_4 = DenseNet201(include_top=False,input_shape=(220,220, 3))
# add new classifier layers
for layer in model_4.layers:
    layer.trainable=False
flat1 = Flatten()(model_4.layers[-1].output)
class1 = Dense(25, activation='relu')(flat1)
output = Dense(2, activation='softmax')(class1)
# define new model
model_4 = Model(inputs=model_4.inputs, outputs=output)
# summarize
model_4.summary()

# In[ ]:


model_4.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# In[ ]:


history_4 = model_4.fit(train_data, validation_data = test_data, epochs=50)

# In[ ]:


acc = history_4.history['accuracy']
val_acc = history_4.history['val_accuracy']

loss = history_4.history['loss']
val_loss = history_4.history['val_loss']

# In[ ]:


plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(range(epochs), acc, label='Training Accuracy')
plt.plot(range(epochs), val_acc, label='Validation Accuracy')
plt.legend(loc='lower right')
plt.title('Training and Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')

plt.subplot(1, 2, 2)
plt.plot(range(epochs), loss, label='Training Loss')
plt.plot(range(epochs), val_loss, label='Validation Loss')
plt.legend(loc='upper right')
plt.title('Training and Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.show()

# In[ ]:


print("Calculating Model Accuracy for Training")
scores = model_4.evaluate(train_data)
print(f"Training Accuracy:{scores[1]*100}")

# In[ ]:


print("Calculating Model Accuracy for Testing")
scores = model_4.evaluate(test_data)
print(f"Testing Accuracy:{scores[1]*100}")

# In[ ]:


classes=["Abnormal","Normal"]

# In[ ]:


#load the image
my_image = load_img('/content/gdrive/My Drive/Abnormal.jpg', target_size=(220, 220))

#preprocess the image
my_image = img_to_array(my_image)
my_image = my_image.reshape((1, my_image.shape[0], my_image.shape[1], my_image.shape[2]))
my_image = preprocess_input(my_image)

#make the prediction
prediction = model_4.predict(my_image)
print(prediction)

val_preds= np.argmax(prediction, axis=1)

print(classes[val_preds[0]])

# In[ ]:


import sklearn.metrics as metrics
from sklearn.metrics import classification_report

y_pred = model_4.predict(test_data)
val_preds = np.argmax(y_pred, axis=1)

val_trues =  test_data.classes
print(classification_report(val_trues, val_preds))

# In[ ]:




# #5 Xception

# In[ ]:


model_5 = Xception(include_top=False,input_shape=(220,220, 3))
# add new classifier layers
for layer in model_5.layers:
    layer.trainable=False
flat1 = Flatten()(model_5.layers[-1].output)
class1 = Dense(25, activation='relu')(flat1)
output = Dense(2, activation='softmax')(class1)
# define new model
model_5 = Model(inputs=model_5.inputs, outputs=output)
# summarize
model_5.summary()

# In[ ]:


model_5.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# In[ ]:


history_5 = model_5.fit(train_data, validation_data = test_data, epochs=50)

# In[ ]:


acc = history_5.history['accuracy']
val_acc = history_5.history['val_accuracy']

loss = history_5.history['loss']
val_loss = history_5.history['val_loss']

# In[ ]:


plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(range(epochs), acc, label='Training Accuracy')
plt.plot(range(epochs), val_acc, label='Validation Accuracy')
plt.legend(loc='lower right')
plt.title('Training and Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')

plt.subplot(1, 2, 2)
plt.plot(range(epochs), loss, label='Training Loss')
plt.plot(range(epochs), val_loss, label='Validation Loss')
plt.legend(loc='upper right')
plt.title('Training and Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.show()

# In[ ]:


print("Calculating Model Accuracy for Training")
scores = model_5.evaluate(train_data)
print(f"Training Accuracy:{scores[1]*100}")

# In[ ]:


print("Calculating Model Accuracy for Testing")
scores = model_5.evaluate(test_data)
print(f"Testing Accuracy:{scores[1]*100}")

# In[ ]:


classes=["Abnormal","Normal"]

# In[ ]:


my_image = load_img('/content/gdrive/My Drive/Normal.jpg', target_size=(220, 220))

#preprocess the image
my_image = img_to_array(my_image)
my_image = my_image.reshape((1, my_image.shape[0], my_image.shape[1], my_image.shape[2]))
my_image = preprocess_input(my_image)

#make the prediction
prediction = model_5.predict(my_image)
print(prediction)

val_preds= np.argmax(prediction, axis=1)

print(classes[val_preds[0]])

# In[ ]:


import sklearn.metrics as metrics
from sklearn.metrics import classification_report

y_pred = model_5.predict(test_data)
val_preds = np.argmax(y_pred, axis=1)

val_trues =  test_data.classes
print(classification_report(val_trues, val_preds))

# In[ ]:




# In[ ]:




# #6 MobileNetV2

# In[ ]:




# In[ ]:


model_6 = MobileNetV2(include_top=False,input_shape=(220,220, 3))
# add new classifier layers
for layer in model_6.layers:
    layer.trainable=False
flat1 = Flatten()(model_6.layers[-1].output)
class1 = Dense(25, activation='relu')(flat1)
output = Dense(2, activation='softmax')(class1)
# define new model
model_6 = Model(inputs=model_6.inputs, outputs=output)
# summarize
model_6.summary()

# In[ ]:


model_6.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# In[ ]:


history_6 = model_6.fit(train_data, validation_data = test_data, epochs=50)

# In[ ]:


acc = history_6.history['accuracy']
val_acc = history_6.history['val_accuracy']

loss = history_6.history['loss']
val_loss = history_6.history['val_loss']

# In[ ]:


plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(range(epochs), acc, label='Training Accuracy')
plt.plot(range(epochs), val_acc, label='Validation Accuracy')
plt.legend(loc='lower right')
plt.title('Training and Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')

plt.subplot(1, 2, 2)
plt.plot(range(epochs), loss, label='Training Loss')
plt.plot(range(epochs), val_loss, label='Validation Loss')
plt.legend(loc='upper right')
plt.title('Training and Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.show()

# In[ ]:


print("Calculating Model Accuracy for Training")
scores = model_6.evaluate(train_data)
print(f"Training Accuracy:{scores[1]*100}")

# In[ ]:


print("Calculating Model Accuracy for Testing")
scores = model_6.evaluate(test_data)
print(f"Testing Accuracy:{scores[1]*100}")

# In[ ]:


classes=["Abnormal","Normal"]

# In[ ]:


my_image = load_img('/content/gdrive/My Drive/Normal.jpg', target_size=(220, 220))

#preprocess the image
my_image = img_to_array(my_image)
my_image = my_image.reshape((1, my_image.shape[0], my_image.shape[1], my_image.shape[2]))
my_image = preprocess_input(my_image)

#make the prediction
prediction = model_6.predict(my_image)
print(prediction)

val_preds= np.argmax(prediction, axis=1)

print(classes[val_preds[0]])

# In[ ]:


import sklearn.metrics as metrics
from sklearn.metrics import classification_report

y_pred = model_6.predict(test_data)
val_preds = np.argmax(y_pred, axis=1)

val_trues =  test_data.classes
print(classification_report(val_trues, val_preds))

# #7 NASNetLarge

# In[ ]:




# In[ ]:


model_7 = NASNetLarge(include_top=False,input_shape=(220,220, 3))
# add new classifier layers
for layer in model_7.layers:
    layer.trainable=False
flat1 = Flatten()(model_7.layers[-1].output)
class1 = Dense(25, activation='relu')(flat1)
output = Dense(2, activation='softmax')(class1)
# define new model
model_7 = Model(inputs=model_7.inputs, outputs=output)
# summarize
model_7.summary()

# In[ ]:


model_7.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# In[ ]:


history_7 = model_7.fit(train_data, validation_data = test_data, epochs=50)

# In[ ]:


acc = history_7.history['accuracy']
val_acc = history_7.history['val_accuracy']

loss = history_7.history['loss']
val_loss = history_7.history['val_loss']

# In[ ]:


plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(range(epochs), acc, label='Training Accuracy')
plt.plot(range(epochs), val_acc, label='Validation Accuracy')
plt.legend(loc='lower right')
plt.title('Training and Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')

plt.subplot(1, 2, 2)
plt.plot(range(epochs), loss, label='Training Loss')
plt.plot(range(epochs), val_loss, label='Validation Loss')
plt.legend(loc='upper right')
plt.title('Training and Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.show()

# In[ ]:


print("Calculating Model Accuracy for Training")
scores = model_7.evaluate(train_data)
print(f"Training Accuracy:{scores[1]*100}")

# In[ ]:


print("Calculating Model Accuracy for Testing")
scores = model_7.evaluate(test_data)
print(f"Testing Accuracy:{scores[1]*100}")

# In[ ]:


classes=["Abnormal","Normal"]

# In[ ]:


my_image = load_img('/content/gdrive/My Drive/Normal.jpg', target_size=(220, 220))

#preprocess the image
my_image = img_to_array(my_image)
my_image = my_image.reshape((1, my_image.shape[0], my_image.shape[1], my_image.shape[2]))
my_image = preprocess_input(my_image)

#make the prediction
prediction = model_7.predict(my_image)
print(prediction)

val_preds= np.argmax(prediction, axis=1)

print(classes[val_preds[0]])

# In[ ]:


import sklearn.metrics as metrics
from sklearn.metrics import classification_report

y_pred = model_7.predict(test_data)
val_preds = np.argmax(y_pred, axis=1)

val_trues =  test_data.classes
print(classification_report(val_trues, val_preds))

# #8 ResNet101V2

# In[ ]:




# In[ ]:


model_8 = ResNet101V2(include_top=False,input_shape=(220,220, 3))
# add new classifier layers
for layer in model_8.layers:
    layer.trainable=False
flat1 = Flatten()(model_8.layers[-1].output)
class1 = Dense(25, activation='relu')(flat1)
output = Dense(2, activation='softmax')(class1)
# define new model
model_8 = Model(inputs=model_8.inputs, outputs=output)
# summarize
model_8.summary()

# In[ ]:


model_8.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# In[ ]:


history_8 = model_8.fit(train_data, validation_data = test_data, epochs=50)

# In[ ]:


acc = history_8.history['accuracy']
val_acc = history_8.history['val_accuracy']

loss = history_8.history['loss']
val_loss = history_8.history['val_loss']

# In[ ]:




# In[ ]:


plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.plot(range(epochs), acc, label='Training Accuracy')
plt.plot(range(epochs), val_acc, label='Validation Accuracy')
plt.legend(loc='lower right')
plt.title('Training and Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')

plt.subplot(1, 2, 2)
plt.plot(range(epochs), loss, label='Training Loss')
plt.plot(range(epochs), val_loss, label='Validation Loss')
plt.legend(loc='upper right')
plt.title('Training and Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.show()

# In[ ]:


print("Calculating Model Accuracy for Training")
scores = model_8.evaluate(train_data)
print(f"Training Accuracy:{scores[1]*100}")

# In[ ]:


print("Calculating Model Accuracy for Testing")
scores = model_8.evaluate(test_data)
print(f"Testing Accuracy:{scores[1]*100}")

# In[ ]:


classes=["Abnormal","Normal"]

# In[ ]:


my_image = load_img('/content/gdrive/My Drive/Normal.jpg', target_size=(220, 220))

#preprocess the image
my_image = img_to_array(my_image)
my_image = my_image.reshape((1, my_image.shape[0], my_image.shape[1], my_image.shape[2]))
my_image = preprocess_input(my_image)

#make the prediction
prediction = model_8.predict(my_image)
print(prediction)

val_preds= np.argmax(prediction, axis=1)

print(classes[val_preds[0]])

# In[ ]:


import sklearn.metrics as metrics
from sklearn.metrics import classification_report

y_pred = model_8.predict(test_data)
val_preds = np.argmax(y_pred, axis=1)

val_trues =  test_data.classes
print(classification_report(val_trues, val_preds))

# In[ ]:




# In[ ]:




# #9 InceptionResNetV2

# In[ ]:


model_9 = InceptionResNetV2(include_top=False,input_shape=(220,220, 3))
# add new classifier layers
for layer in model_9.layers:
    layer.trainable=False
flat1 = Flatten()(model_9.layers[-1].output)
class1 = Dense(25, activation='relu')(flat1)
output = Dense(2, activation='softmax')(class1)
# define new model
model_9 = Model(inputs=model_9.inputs, outputs=output)
# summarize
model_9.summary()

# In[ ]:


model_9.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# In[ ]:


history_9 = model_9.fit(train_data, validation_data = test_data, epochs=50)

# In[ ]:


acc = history_9.history['accuracy']
val_acc = history_9.history['val_accuracy']

loss = history_9.history['loss']
val_loss = history_9.history['val_loss']

# In[ ]:


plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.plot(range(epochs), acc, label='Training Accuracy')
plt.plot(range(epochs), val_acc, label='Validation Accuracy')
plt.legend(loc='lower right')
plt.title('Training and Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')

plt.subplot(1, 2, 2)
plt.plot(range(epochs), loss, label='Training Loss')
plt.plot(range(epochs), val_loss, label='Validation Loss')
plt.legend(loc='upper right')
plt.title('Training and Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.show()

# In[ ]:


print("Calculating Model Accuracy for Training")
scores = model_9.evaluate(train_data)
print(f"Training Accuracy:{scores[1]*100}")

# In[ ]:


print("Calculating Model Accuracy for Testing")
scores = model_9.evaluate(test_data)
print(f"Testing Accuracy:{scores[1]*100}")

# In[ ]:


classes=["Abnormal","Normal"]

# In[ ]:


my_image = load_img('/content/gdrive/My Drive/Normal.jpg', target_size=(220, 220))

#preprocess the image
my_image = img_to_array(my_image)
my_image = my_image.reshape((1, my_image.shape[0], my_image.shape[1], my_image.shape[2]))
my_image = preprocess_input(my_image)

#make the prediction
prediction = model_9.predict(my_image)
print(prediction)

val_preds= np.argmax(prediction, axis=1)

print(classes[val_preds[0]])

# In[ ]:


import sklearn.metrics as metrics
from sklearn.metrics import classification_report

y_pred = model_9.predict(test_data)
val_preds = np.argmax(y_pred, axis=1)

val_trues =  test_data.classes
print(classification_report(val_trues, val_preds))

# In[ ]:




# #10 MobileNet

# # New Section

# In[ ]:




# In[ ]:


model_10 = MobileNet(include_top=False,input_shape=(220,220, 3))
# add new classifier layers
for layer in model_10.layers:
    layer.trainable=False
flat1 = Flatten()(model_10.layers[-1].output)
class1 = Dense(25, activation='relu')(flat1)
output = Dense(2, activation='softmax')(class1)
# define new model
model_10 = Model(inputs=model_10.inputs, outputs=output)
# summarize
model_10.summary()

# In[ ]:


model_10.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# In[ ]:


history_10 = model_10.fit(train_data, validation_data = test_data, epochs=50)

# In[ ]:


acc = history_10.history['accuracy']
val_acc = history_10.history['val_accuracy']

loss = history_10.history['loss']
val_loss = history_10.history['val_loss']

# In[ ]:


plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.plot(range(epochs), acc, label='Training Accuracy')
plt.plot(range(epochs), val_acc, label='Validation Accuracy')
plt.legend(loc='lower right')
plt.title('Training and Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')

plt.subplot(1, 2, 2)
plt.plot(range(epochs), loss, label='Training Loss')
plt.plot(range(epochs), val_loss, label='Validation Loss')
plt.legend(loc='upper right')
plt.title('Training and Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.show()

# In[ ]:


print("Calculating Model Accuracy for Training")
scores = model_10.evaluate(train_data)
print(f"Training Accuracy:{scores[1]*100}")

# In[ ]:


print("Calculating Model Accuracy for Testing")
scores = model_10.evaluate(test_data)
print(f"Testing Accuracy:{scores[1]*100}")

# In[ ]:


classes=["Abnormal","Normal"]

# In[ ]:


my_image = load_img('/content/gdrive/My Drive/Normal.jpg', target_size=(220, 220))

#preprocess the image
my_image = img_to_array(my_image)
my_image = my_image.reshape((1, my_image.shape[0], my_image.shape[1], my_image.shape[2]))
my_image = preprocess_input(my_image)

#make the prediction
prediction = model_10.predict(my_image)
print(prediction)

val_preds= np.argmax(prediction, axis=1)

print(classes[val_preds[0]])

# In[ ]:


import sklearn.metrics as metrics
from sklearn.metrics import classification_report

y_pred = model_10.predict(test_data)
val_preds = np.argmax(y_pred, axis=1)

val_trues =  test_data.classes
print(classification_report(val_trues, val_preds))

# In[ ]:




# # Proposed CNN Model

# In[ ]:


import os
import numpy as np
import keras
from keras import models
from keras import layers
from keras.preprocessing.image import ImageDataGenerator
from keras import regularizers
from keras import optimizers
from keras.callbacks import ModelCheckpoint

PomeNetModel=models.Sequential()

PomeNetModel.add(layers.Conv2D(64, (3, 3), activation='relu', input_shape=(220, 220, 3)))
PomeNetModel.add(layers.Conv2D(64, (3, 3), activation='relu'))
PomeNetModel.add(layers.MaxPooling2D(pool_size=(2, 2)))
PomeNetModel.add(layers.Dropout(0.2))

PomeNetModel.add(layers.Conv2D(128, (3, 3), activation='relu'))
PomeNetModel.add(layers.Conv2D(128, (3, 3), activation='relu'))
PomeNetModel.add(layers.MaxPooling2D(pool_size=(2, 2)))
PomeNetModel.add(layers.Dropout(0.2))

PomeNetModel.add(layers.Flatten())
PomeNetModel.add(layers.Dense(512, kernel_regularizer=regularizers.l2(0.001), activation='relu'))
PomeNetModel.add(layers.Dropout(0.2))
PomeNetModel.add(layers.Dense(2, activation='softmax'))

PomeNetModel.compile(loss='categorical_crossentropy',optimizer=optimizers.Adam(lr=1e-4),metrics=['accuracy'])
PomeNetModel.summary()

filepath="PomeNetModel.h5"
checkpoint = ModelCheckpoint(filepath, save_best_only=True)
callbacks_list = [checkpoint]

# #To Visulize the Model

# In[ ]:


pip install visualkeras

# In[ ]:


import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# In[ ]:


import visualkeras
visualkeras.layered_view(PomeNetModel, legend=True,type_ignore=[Sequential], scale_xy=0.5, to_file='model.png')

# In[ ]:




# In[ ]:




# In[ ]:




# #Flowchart of the model

# In[ ]:


from tensorflow.keras.utils import plot_model
plot_model(PomeNetModel,
           to_file='keras_PomeNetModel_plot.png',
           show_shapes=True,
           show_layer_names=True)

# In[ ]:




# In[ ]:




# In[ ]:




# In[ ]:


train_dir='/content/gdrive/My Drive/PomegranateBDTrain/'
validation_dir='/content/gdrive/My Drive/PomegranateBDTest/'

# In[ ]:


batch_size=32
number_of_training_samples=2400
number_of_test_samples=600
epochs=40

# In[ ]:


train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=40,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,)

# Note that the validation data should not be augmented!
test_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
        # This is the target directory
        train_dir,
        target_size=(220, 220),
        batch_size=batch_size)

validation_generator = test_datagen.flow_from_directory(
        validation_dir,
        target_size=(220, 220),
        batch_size=batch_size, shuffle=False)

# ## Model Training

# In[ ]:


PomeNetModel.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# In[ ]:


import math

history = PomeNetModel.fit_generator(
      train_generator,
      steps_per_epoch=math.ceil(number_of_training_samples//batch_size),
      epochs=40,
      callbacks=callbacks_list,
      validation_data=validation_generator,
      validation_steps=math.ceil(number_of_test_samples//batch_size))

# In[ ]:


print("Calculating Model Accuracy for Training")
scores = PomeNetModel.evaluate(train_generator)
print(f"Training Accuracy:{scores[1]*100}")

# In[ ]:


print("Calculating Model Accuracy for Testing")
scores = PomeNetModel.evaluate(validation_generator)
print(f"Testing Accuracy:{scores[1]*100}")

# In[ ]:


acc = history.history['accuracy']
val_acc = history.history['val_accuracy']

loss = history.history['loss']
val_loss = history.history['val_loss']

# In[ ]:


plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(range(epochs), acc, label='Training Accuracy')
plt.plot(range(epochs), val_acc, label='Validation Accuracy')
plt.legend(loc='lower right')
plt.title('Training and Validation Accuracy')
plt.ylabel('Accuracy')
plt.xlabel('Epochs')

plt.subplot(1, 2, 2)
plt.plot(range(epochs), loss, label='Training Loss')
plt.plot(range(epochs), val_loss, label='Validation Loss')
plt.legend(loc='upper right')
plt.title('Training and Validation Loss')
plt.ylabel('Loss')
plt.xlabel('Epochs')
plt.show()

# In[ ]:


plt.figure(figsize =(5,5))
plt.plot(history.history['accuracy'], color='r')
plt.plot(history.history['val_accuracy'], color='b')
plt.title('Model Accuracy')
plt.ylabel('Accuracy')
plt.xlabel('Epochs')
plt.legend(['train','val'])
plt.show()

# In[ ]:




# In[ ]:




# In[ ]:




# In[ ]:


PomeNetModel.compile(optimizer='Adam', loss='categorical_crossentropy', metrics=['accuracy'])

# In[ ]:


step_size_train=train_generator.n//train_generator.batch_size
history = PomeNetModel.fit_generator(generator=train_generator, steps_per_epoch=step_size_train, epochs=30,  verbose=1, validation_data=val_generator)

# In[ ]:




# #Classification report and Confusion Matrix

# In[ ]:


from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

# In[ ]:


#Confution Matrix and Classification Report
Y_pred = PomeNetModel.predict_generator(val_generator, val_generator.n // val_generator.batch_size+1)
y_pred = np.argmax(Y_pred, axis=1)


# In[ ]:


print(val_generator.classes)


# In[ ]:


print('Confusion Matrix')
print(confusion_matrix(val_generator.classes, y_pred))

# In[ ]:


print('Classification Report')
target_names = ['Bacterial_Blight','Healthy']
print(classification_report(val_generator.classes, y_pred, target_names=target_names))

# In[ ]:


import seaborn as sns
cm=confusion_matrix(val_generator.classes, y_pred)
sns.heatmap(cm, square=True, annot=True, cbar=False, cmap=plt.cm.Blues)
plt.xlabel('Predicted Values')
plt.ylabel('True Values')

# In[ ]:


import seaborn as sns
import matplotlib.pyplot as plt

ax= plt.subplot()
sns.heatmap(cm, annot=True, ax = ax); #annot=True to annotate cells

# labels, title and ticks
ax.set_xlabel('Predicted labels');ax.set_ylabel('True labels');
ax.set_title('Confusion Matrix');
ax.xaxis.set_ticklabels(['Bacterial_Blight','Healthy']); ax.yaxis.set_ticklabels(['Bacterial_Blight','Healthy'])

# In[ ]:


from sklearn.metrics import accuracy_score
results = confusion_matrix(val_generator.classes,y_pred)
print('Confusion Matrix :')
print(results)
print('Accuracy Score :',accuracy_score(val_generator.classes,y_pred))
print('Report : ')
print(classification_report(val_generator.classes,y_pred,target_names=target_names))

sns.heatmap(results/np.sum(results), annot=True,
            fmt='.2%', cmap='Blues')

# In[ ]:


import numpy as np
from sklearn import metrics
fpr, tpr, thresholds = metrics.roc_curve(val_generator.classes, y_pred, pos_label=1)
metrics.auc(fpr, tpr)

# In[ ]:


fig, ax = plt.subplots(figsize=(8,5))
ax.plot(fpr, tpr)
ax.plot(np.linspace(0, 1, 100),
         np.linspace(0, 1, 100),
         label='baseline',
         linestyle='--')
plt.title('Receiver Operating Characteristic Curve', fontsize=14)
plt.ylabel('Total Positive Rate', fontsize=12)
plt.xlabel('False Positive Rate', fontsize=12)
plt.legend(fontsize=12);

# In[ ]:




# In[ ]:




# In[ ]:




# In[ ]:




# In[ ]:




# In[ ]:




# In[ ]:




# In[ ]:




# In[ ]:



