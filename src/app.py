import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Hotel Reservation Cancellation",
    page_icon="🏨",
    layout="centered"
)

st.title("🏨 Hotel Reservation Cancellation / Otel Rezervasyon İptali")

st.write("""
Bu uygulama, otel rezervasyon bilgilerinden hareketle rezervasyonun iptal edilme olasılığını tahmin eder.

This application predicts the probability of hotel reservation cancellation based on booking and guest information.
""")

model = joblib.load("hotel_reservation_model.pkl")
feature_columns = joblib.load("feature_columns.pkl")

no_of_adults = st.number_input("Number of Adults / Yetişkin Sayısı", 0, 10, 2)
no_of_children = st.number_input("Number of Children / Çocuk Sayısı", 0, 10, 0)
no_of_weekend_nights = st.number_input("Weekend Nights / Hafta Sonu Gece Sayısı", 0, 10, 1)
no_of_week_nights = st.number_input("Week Nights / Hafta İçi Gece Sayısı", 0, 20, 2)
type_of_meal_plan = st.number_input("Meal Plan Type / Yemek Planı Türü", 0, 5, 0)
required_car_parking_space = st.selectbox("Car Parking Required / Otopark İhtiyacı", [0, 1])
room_type_reserved = st.number_input("Room Type Reserved / Oda Türü", 0, 10, 0)
lead_time = st.number_input("Lead Time / Rezervasyon-Giriş Arası Gün", 0, 500, 100)
arrival_year = st.number_input("Arrival Year / Giriş Yılı", 2017, 2020, 2018)
arrival_month = st.number_input("Arrival Month / Giriş Ayı", 1, 12, 7)
arrival_date = st.number_input("Arrival Date / Giriş Günü", 1, 31, 15)
market_segment_type = st.number_input("Market Segment Type / Pazar Segmenti", 0, 10, 1)
repeated_guest = st.selectbox("Repeated Guest / Tekrar Gelen Müşteri", [0, 1])
no_of_previous_cancellations = st.number_input("Previous Cancellations / Önceki İptaller", 0, 20, 0)
no_of_previous_bookings_not_canceled = st.number_input("Previous Non-Canceled Bookings / Önceki Gerçekleşen Rezervasyonlar", 0, 100, 0)
avg_price_per_room = st.number_input("Average Price per Room / Ortalama Oda Fiyatı", 0.0, 1000.0, 100.0)
no_of_special_requests = st.number_input("Special Requests / Özel İstek Sayısı", 0, 10, 1)

total_nights = no_of_weekend_nights + no_of_week_nights
total_guests = no_of_adults + no_of_children
price_per_guest = avg_price_per_room / max(total_guests, 1)
estimated_booking_value = total_nights * avg_price_per_room
has_previous_success = int(no_of_previous_bookings_not_canceled > 0)

input_df = pd.DataFrame({
    "no_of_adults": [no_of_adults],
    "no_of_children": [no_of_children],
    "no_of_weekend_nights": [no_of_weekend_nights],
    "no_of_week_nights": [no_of_week_nights],
    "type_of_meal_plan": [type_of_meal_plan],
    "required_car_parking_space": [required_car_parking_space],
    "room_type_reserved": [room_type_reserved],
    "lead_time": [lead_time],
    "arrival_year": [arrival_year],
    "arrival_month": [arrival_month],
    "arrival_date": [arrival_date],
    "market_segment_type": [market_segment_type],
    "repeated_guest": [repeated_guest],
    "no_of_previous_cancellations": [no_of_previous_cancellations],
    "no_of_previous_bookings_not_canceled": [no_of_previous_bookings_not_canceled],
    "avg_price_per_room": [avg_price_per_room],
    "no_of_special_requests": [no_of_special_requests],
    "total_nights": [total_nights],
    "total_guests": [total_guests],
    "price_per_guest": [price_per_guest],
    "estimated_booking_value": [estimated_booking_value],
    "has_previous_success": [has_previous_success]
})

input_df = input_df[feature_columns]

if st.button("Predict Cancellation / İptal Tahmini Yap"):
    cancel_probability = model.predict_proba(input_df)[:, 1][0]

    st.write(f"Cancellation Probability: **{cancel_probability:.2%}**")
    st.write(f"İptal Olasılığı: **{cancel_probability:.2%}**")

    if cancel_probability >= 0.50:
        st.error("⚠️ Prediction: Reservation is likely to be canceled.")
        st.error("⚠️ Tahmin: Rezervasyonun iptal edilme olasılığı yüksek.")
    else:
        st.success("✅ Prediction: Reservation is likely to be completed.")
        st.success("✅ Tahmin: Rezervasyonun gerçekleşme olasılığı yüksek.")