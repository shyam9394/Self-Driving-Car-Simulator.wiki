# Self Driving Car Simulator
## Overview
The main goal of this project is to clone human behavior using a 10-layer Deep Neural network. A car is simply driven in simulated environment by the user. The system records images for each frame from three different positions and respective steering angles. These images are used to train the Neural network. The validation phase is nothing but letting the car run in autonomous mode with the trained model running in background.

## Dependencies
Tensorflow
Keras
socketio


## Implementation
The implementation of self driving car has three phases.
Creating the Convolutional Neural Network
Training the model
Validating the model

### Creating the Convolutional Neural Network
Convolutional Neural networks are very similar to traditional Neural Networks. It is usually used to process images and to train models with dataset containing images. A 10-Layer neural network is used for this project and these layers process images and make a fully connected layer in the final step.

   `model = Sequential()`
The object model is the model itself, and the sequential class initializes the Neural Network.

    model.add(Lambda(lambda x: x/127.5-1.0, input_shape=INPUT_SHAPE))
Lambda is used to normalize images to avoid saturation, which can affect image processing

    model.add(Conv2D(24, 5, 5, activation='elu'))
Creating first covolution layer where (24, 5, 5) represents (24 convolution filters , no.rows of filter, no.columns of filter ).

    model.add(MaxPooling2D(pool_size = (2,2)))
Creating first pooling layer where (2,2) is the size of the pool.

    model.add(Conv2D(36, 5, 5, activation='elu'))
Creating second covolution layer where 36, 5, 5) represents (36 convolution filters , 5 rows of filter, 5 columns of filter )

    model.add(MaxPooling2D(pool_size = (2,2)))
Creating first pooling layer where (2,2) is the size of the pool.

    model.add(Conv2D(48, 5, 5, activation='elu'))
Creating second covolution layer where 48, 5, 5) represents (48 convolution filters , 5 rows of filter, 5 columns of filter )

    model.add(MaxPooling2D(pool_size = (2,2)))
   Creating first pooling layer where (2,2) is the size of the pool.

    model.add(Dropout(args.keep_prob))
    model.add(Flatten())
    model.add(Dense(100, activation='elu'))
    model.add(Dense(50, activation='elu'))
    model.add(Dense(10, activation='elu'))
    model.add(Dense(1))
    model.summary()




