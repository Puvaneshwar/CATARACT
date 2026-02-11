import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model

# ==============================
# RESET EVERYTHING (IMPORTANT)
# ==============================
tf.keras.backend.clear_session()

# ==============================
# PATH (DO NOT CHANGE)
# ==============================
DATASET_PATH = r"D:\cataract\dataset"

# ==============================
# SETTINGS
# ==============================
IMG_SIZE = 224
BATCH_SIZE = 8
EPOCHS = 3

# ==============================
# DATA GENERATOR (ONLY 2 CLASSES)
# ==============================
datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    validation_split=0.2
)

train_data = datagen.flow_from_directory(
    DATASET_PATH,
    classes=["cataract", "normal"],   # ✅ FORCE 2 CLASSES
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="binary",
    color_mode="rgb",                 # ✅ FORCE RGB
    subset="training"
)

val_data = datagen.flow_from_directory(
    DATASET_PATH,
    classes=["cataract", "normal"],   # ✅ FORCE 2 CLASSES
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="binary",
    color_mode="rgb",                 # ✅ FORCE RGB
    subset="validation"
)

# ==============================
# MODEL (FRESH LOAD)
# ==============================
base_model = EfficientNetB0(
    weights="imagenet",
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
output = Dense(1, activation="sigmoid")(x)

model = Model(inputs=base_model.input, outputs=output)

# ==============================
# COMPILE
# ==============================
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# ==============================
# TRAIN
# ==============================
model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS
)

# ==============================
# SAVE
# ==============================
model.save("cataract_model.h5")
print("✅ MODEL TRAINED & SAVED SUCCESSFULLY")
