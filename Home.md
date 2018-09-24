# Self Driving Car Simulator

![](https://github.com/shyam9394/Self-Driving-Car-Simulator/blob/master/car%201.png?raw=true)
## Overview
The main goal of this project is to clone human behavior using a 10-layer Deep Neural network. A car is simply driven in simulated environment by the user. The system records images for each frame from three different positions and respective steering angles. These images are used to train the Neural network. The validation phase is nothing but letting the car run in autonomous mode with the trained model running in background.

Note: This is a part of Udacity project with modified code.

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


![](https://github.com/shyam9394/Self-Driving-Car-Simulator/blob/master/NN%20flowchart.jpg?raw=true)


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
Reduces over-fitting in the neural network.

    model.add(Flatten())  
Creating a single long feature vector that serves as input layer for the neural network.

    model.add(Dense(100, activation='elu'))
    model.add(Dense(50, activation='elu'))
    model.add(Dense(10, activation='elu'))
    model.add(Dense(1))

Creating a fully connected Convolution Neural Network

    model.summary()  
This summarizes the previously completed steps.

### Training the model
Before training the model (driving the car), values for several arguments are specified.

` parser = argparse.ArgumentParser(description='Behavioral Cloning Training Program')  `  
Creating behavioral cloning.  

`parser.add_argument('-d', help='data directory',        dest='data_dir',          type=str,   default='data')`  
Specifying the directory.   

`parser.add_argument('-t', help='test size fraction',    dest='test_size',         type=float, default=0.2)`   
Setting the test set to 20% of the original dataset.

`parser.add_argument('-k', help='drop out probability',  dest='keep_prob',         type=float, default=0.5)`     
Setting dropout probability as 0.5.

 `parser.add_argument('-n', help='number of epochs',      dest='nb_epoch',          type=int,   default=10)`   
Specifying no.of epochs as 10.

 `parser.add_argument('-s', help='samples per epoch',  dest='samples_per_epoch', type=int, default=25000)`  
Setting 25000 pictures per epoch.

    `parser.add_argument('-b', help='batch size',   dest='batch_size',   type=int,   default=50)`  
Making the batch size as 50.

    `parser.add_argument('-o', help='save best models only', dest='save_best_only',    type=s2b,   default='true')`
Saving only the best models.

    `parser.add_argument('-l', help='learning rate',    dest='learning_rate',   type=float, default=1.0e-4)`
Learning rate is the parameter considered when training the model.

    `args = parser.parse_args()`

Now the car is trained after recording images of driving car from three cameras, front, left and right for 5 laps.

### Validating the model
The best trained models are saved with .h5 format and these files are used to run the car in autonomous mode.


`MAX_SPEED = 25`  
`MIN_SPEED = 8`

set min/max speed for our autonomous car  

`speed_limit = MAX_SPEED`  
Setting speed limit

`@sio.on('telemetry')`  
`def telemetry(sid, data):`

Registering event handler for the server

    `if data:`
      
`steering_angle = float(data["steering_angle"])`    
Current steering angle

`throttle = float(data["throttle"]) ` 
Current throttle

`speed = float(data["speed"])  `   
Current speed
        
`image = Image.open(BytesIO(base64.b64decode(data["image"])))`
`try:`  
`image = np.asarray(image)`   
`image = utils.preprocess(image) `   
`image = np.array([image])`

Current image from the center camera of the car  

`steering_angle = float(model.predict(image, batch_size=1))`  
predict the steering angle for the image

         
`if speed > speed_limit:`  
`speed_limit = MIN_SPEED`    
slow down  
  
`else:`

`speed_limit = MAX_SPEED`  
`Setting speed limit`

`throttle = 1.0 - steering_angle**2 - (speed/speed_limit)**2`  
Setting throttle

## Observations.
The car drove perfectly on its own on the road for infinite no.of laps. The car even applied brakes at sharp corners.

## Future considerations
This project can be taken to a whole level like recognizing traffic lights, identifying road signs, stopping for pedestrians, different driving behaviors in different seasons