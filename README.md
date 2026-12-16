# CSC413 Final Project

All the coding work was done on Google Colab, so the .ipynb file contains the Colab version of the python code stored in separate cells. 
This is because the code was taking a while when running local via CPU so using Colabs runtime T4 GPU made it a lot quicker to run. 
I hope this is fine. Here is a link to open it up in colab 

https://colab.research.google.com/github/nbutler0525/csc413finalproject/blob/main/CSC413Project.ipynb?authuser=1

# Introduction

This project builds two models, an LSTM network and a HAR-RV model to predict the next 5-day log volatility of the S&P 500. The LSTM network
uses the previous 60 days along with 5 features and the HAR-RV model uses 3 separate past realized volatilities to make predictions. The two
models are compared against each other using MSE. 

# Model

[!Model Architecture](modelstruct.png)

Input: N series of 60 day windows containing 5 features (N x 60 x 5)

Output: The log realized volatility of the next 5 trading days

Output from model.summary on Google Colab:

Model: "sequential"
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┓
┃ Layer (type)                    ┃ Output Shape           ┃       Param # ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━┩
│ lstm (LSTM)                     │ (None, 64)             │        17,920 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dropout (Dropout)               │ (None, 64)             │             0 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dense (Dense)                   │ (None, 1)              │            65 │
└─────────────────────────────────┴────────────────────────┴───────────────┘
 Total params: 53,957 (210.77 KB)
 Trainable params: 17,985 (70.25 KB)
 Non-trainable params: 0 (0.00 B)
 Optimizer params: 35,972 (140.52 KB)

 The model is made with a single LSTM layer with 64 units so in total it has 17985 trainable weights. 
 They come from having four gates each of them have the 5 features, the 64 units for the hidden state, and then 64 bias weights. Then,
 the output layer computes a single value from the 64 units of the LSTM layer + 1 bias. So we have:

 4 * (64*5 + 64x64 + 64) = 17920 
 17920 + 65 = 17985 trainable weights

# Data

The source of the data comes from Yahoo Finance (yfinance) and consists of 13 Large US stocks  NVDA, AAPL, MSFT, PFE, AMZN, JPM, XOM, CAT, JNJ, 
WMT, PG, NEE and the S&P 500. 

The data is split into training, validation, and test sets. The training set consists of all stocks from the timer period 2000-2015. The 
validation set and test set consist only of the S&P 500 and the time periods range from 2015-2020 and 2020-2025 respectively. 

The last 5 rows of the training and validation sets are removed to prevent leakage as the target is built from the next 5 day log realized 
volatility.

The training, validation, and test set feature data for the LSTM were normalized to bring them into similar scales and then were denormalized 
to bring them back to normal scale for the graphs, MSE calculations, and comparison with HAR-RV which isn't normalized. 

# Training

First started by using 1 LSTM layer with 64 units within the layer. Added a second layer and the MSE started increasing for the validation and
test set. Then,

# Results
Model        Val MSE        TEST MSE

HAR-RV       0.2932         0.2256
LSTM         0.2373         0.1772

The MSE for both sets on each model is computed using the predicted log realized volatility and the target (actual) log realized volatility

The LSTM attains higher accuracy in both sets compared to the HAR-RV model. This can be explained by two things. The first being that the LSTM
is capable of mapping non-linear patterns seen in every stock while the HAR-RV model can struggle as it uses linear combinations of past RV in
order to predict the target. The second thing is that the LSTM is trained with the VIX feature which is the expected realized volatility of the
S&P 500 which is directly related to what is being predicted. It is hard to conclude whether or not which aspect gave the LSTM the edge in accuracy and can only really be properly demonstrated if a HAR-RV model with a VIX feature was trained, tested and compared against. 

# Ethical Considerations

All of the datasets used for training, validating, and testing of the models are obtained from
Yahoo Finance, specifically by using the yfinance library in python. One issue is that this project
uses the stock data of successful companies rather than companies that are smaller and less successful.
This means that the trained model doesn’t see the patterns that the stocks of less successful companies
tend to follow and shouldn’t be used to forecast the volatility of smaller company stocks, and any
such use is at the user’s own discretion.

Stock markets are highly unpredictable and are susceptible to sudden shifts at any given
moment. Despite being able to reduce the forecasting risk, the models developed in this project do
not guarantee real world success. Therefore, the results and findings from this project are only for
research purposes and not to be seen as financial advice.

# Authors

Noah Butler. Completed Individually

