# Hotel Reservation Cancellation Classification

## Project Overview

Hotel reservation cancellations can cause revenue loss and operational challenges for hotels. Accurately predicting cancellation behavior helps improve room allocation, pricing strategies, and customer relationship management.

This project uses machine learning techniques to predict whether a hotel reservation will be canceled based on booking information, customer characteristics, and reservation history.

The final model was built using CatBoost and enhanced with feature engineering techniques.

---

## Dataset

This project is based on the Kaggle Playground Series Season 3 Episode 7 competition dataset.

### Target Variable

- booking_status
  - 0 = Reservation Not Canceled
  - 1 = Reservation Canceled

---

## Feature Engineering

Several new features were created to improve predictive performance:

- total_nights
- total_guests
- price_per_guest
- estimated_booking_value
- has_previous_success

These variables capture booking value, guest density, and stay duration patterns.

---

## Model

CatBoost Classifier

### Validation Performance

- Validation ROC-AUC: 0.8967

### Kaggle Results

- Public Score: 0.90550
- Private Score: 0.89617

---

## Streamlit Application

The application allows users to enter reservation details and receive an estimated cancellation probability.

Users can:

- Enter booking information
- Calculate cancellation probability
- View cancellation risk instantly

### Live Demo

[Hugging Face Space](https://huggingface.co/spaces/MSK34/hotel-reservation-cancellation-classification)

---

## Kaggle Notebook

[Kaggle Notebook](https://www.kaggle.com/code/mhskaya/hotel-reservation-cancellation-classification)

---

## Project Structure

```text
hotel-reservation-cancellation-classification
│
├── src
│   ├── app.py
│   ├── hotel_reservation_model.pkl
│   └── feature_columns.pkl
│
├── requirements.txt
├── hotel_reservation_cancellation_analysis.ipynb
└── README.md
```

---

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-Learn
- CatBoost
- Streamlit
- Joblib

---

## Results

The model successfully identifies reservation cancellation patterns and demonstrates strong predictive performance using booking characteristics and customer behavior indicators.