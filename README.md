# CSC413 Final Project

All the coding work was done on Google Colab, so the .ipynb file contains the Colab version of the python code stored in separate cells. 
This is because the code was taking a while when running local via CPU so using Colabs runtime T4 GPU made it a lot quicker to run. 
I hope this is fine. Here is a link to open it up in colab 

https://colab.research.google.com/github/nbutler0525/csc413finalproject/blob/main/CSC413Project.ipynb?authuser=1

# MODEL
This project builds two models, an LSTM network and a HAR-RV model to predict the next 5-day log volatility of the S&P 500. The LSTM network
uses the previous 60 days along with 5 features and the HAR-RV model uses 3 separate past realized volatilities to make predictions. The two
models are compared against each other using MSE. 

