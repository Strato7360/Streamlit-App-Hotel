import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os
from datetime import date, timedelta

st.set_page_config(page_title='Hotel Booking Cancellation Predictor', page_icon='🏨', layout='wide')

MODEL_FILE = 'model.pkl'
FEATURE_FILE = 'feature_columns.json'
INFO_FILE = 'model_info.json'
DATA_FILE = 'dashboard_data.csv.gz'

MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July',
          'August', 'September', 'October', 'November', 'December']
COUNTRY_NAMES = {'PRT': 'Portugal', 'GBR': 'United Kingdom', 'FRA': 'France', 'ESP': 'Spain',
                 'DEU': 'Germany', 'ITA': 'Italy', 'IRL': 'Ireland', 'BEL': 'Belgium',
                 'BRA': 'Brazil', 'NLD': 'Netherlands', 'USA': 'United States',
                 'CHE': 'Switzerland', 'CN': 'China', 'AUT': 'Austria', 'SWE': 'Sweden',
                 'Other': 'Other country'}


# ==========================================================
# LOAD MODEL, FEATURE LIST, MODEL INFO AND DASHBOARD DATA
# ==========================================================
@st.cache_resource
def load_model():
    return joblib.load(MODEL_FILE)


@st.cache_data
def load_json(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


@st.cache_data
def load_data():
    data = pd.read_csv(DATA_FILE, parse_dates=['arrival_date'])
    data['month_label'] = data['arrival_date'].dt.month.astype(str).str.zfill(2) + ' ' + data['arrival_date_month'].str[:3]
    data['lead_band'] = pd.cut(data['lead_time'], [-1, 7, 30, 90, 180, 400],
                               labels=['1) 0-7 days', '2) 8-30 days', '3) 31-90 days',
                                       '4) 91-180 days', '5) 180+ days'])
    data['revenue'] = data['adr'] * data['total_nights']
    return data


missing_files = [f for f in [MODEL_FILE, FEATURE_FILE, INFO_FILE, DATA_FILE] if not os.path.exists(f)]
if missing_files:
    st.error(f'❌ Missing files: {missing_files}. Upload them to the same GitHub folder as app.py.')
    st.stop()

model = load_model()
feature_cols = load_json(FEATURE_FILE)
info = load_json(INFO_FILE)
data = load_data()
metrics = info['metrics']

st.title('🏨 Hotel Booking Cancellation Predictor')
st.caption('Decision support for hotel reservation managers: cancellation statistics, '
           'booking-level cancellation risk and recommended actions.')

# ==========================================================
# SIDEBAR - SELECTED MODEL AND FILTERS
# ==========================================================
with st.sidebar:
    st.header('🤖 Selected model')
    st.write(f"**{info['model_name']}**")
    st.write(f"Trained on: **{info['training_data']}** booking data")
    st.write(f"Accuracy: **{metrics['Accuracy']:.1%}**")
    st.write(f"Precision: **{metrics['Precision']:.1%}**")
    st.write(f"Recall: **{metrics['Recall']:.1%}**")
    st.write(f"F1 score: **{metrics['F1 Score']:.3f}**")
    st.write(f"ROC-AUC: **{metrics['ROC-AUC']:.3f}**")
    st.divider()
    st.header('🔎 Dashboard filters')
    hotels = st.multiselect('Hotel', sorted(data['hotel'].unique()), default=sorted(data['hotel'].unique()))
    years = st.multiselect('Arrival year', sorted(data['arrival_date_year'].unique()),
                           default=sorted(data['arrival_date_year'].unique()))

view = data[data['hotel'].isin(hotels) & data['arrival_date_year'].isin(years)]

tab_dash, tab_pred, tab_perf, tab_rec = st.tabs(
    ['📊 Booking Dashboard', '🔮 Predict Cancellation', '🏆 Model Performance', '💡 Recommendations'])

# ==========================================================
# TAB 1 - HOTEL BOOKING DASHBOARD
# ==========================================================
with tab_dash:
    if view.empty:
        st.warning('No bookings match the selected filters.')
    else:
        cancelled = view[view['is_cancelled'] == 1]
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric('Total bookings', f"{len(view):,}")
        k2.metric('Cancelled bookings', f"{len(cancelled):,}")
        k3.metric('Cancellation rate', f"{view['is_cancelled'].mean():.1%}")
        k4.metric('Average daily rate', f"€{view['adr'].mean():.0f}")
        k5.metric('Revenue lost to cancellations', f"€{cancelled['revenue'].sum() / 1e6:.1f}M")

        c1, c2 = st.columns(2)
        with c1:
            st.subheader('Cancellation rate by arrival month (%)')
            monthly = (view.pivot_table(index='month_label', columns='hotel',
                                        values='is_cancelled', aggfunc='mean') * 100).round(1)
            st.line_chart(monthly)
        with c2:
            st.subheader('Bookings by month: kept vs cancelled')
            status = view.assign(Status=np.where(view['is_cancelled'] == 1, 'Cancelled', 'Kept'))
            st.bar_chart(status.pivot_table(index='month_label', columns='Status',
                                            values='lead_time', aggfunc='count'))

        c3, c4 = st.columns(2)
        with c3:
            st.subheader('Cancellation rate by market segment (%)')
            st.bar_chart((view.groupby('market_segment')['is_cancelled'].mean() * 100).round(1))
        with c4:
            st.subheader('Cancellation rate by lead time (%)')
            st.bar_chart((view.groupby('lead_band', observed=True)['is_cancelled'].mean() * 100).round(1))

        c5, c6 = st.columns(2)
        with c5:
            st.subheader('Cancellation rate by deposit type (%)')
            st.bar_chart((view.groupby('deposit_type')['is_cancelled'].mean() * 100).round(1))
        with c6:
            st.subheader('Cancellation rate by customer type (%)')
            st.bar_chart((view.groupby('customer_type')['is_cancelled'].mean() * 100).round(1))

        st.subheader('Room inventory: bookings and cancellations by reserved room type')
        rooms = view.groupby('reserved_room_type').agg(
            Bookings=('is_cancelled', 'size'),
            Cancellation_rate_pct=('is_cancelled', lambda s: round(s.mean() * 100, 1)),
            Avg_daily_rate=('adr', lambda s: round(s.mean(), 1)),
            Given_a_different_room_pct=('room_changed', lambda s: round(s.mean() * 100, 1)))
        st.dataframe(rooms)

        st.subheader('Top countries by bookings')
        countries = view.groupby('country_grp').agg(
            Bookings=('is_cancelled', 'size'),
            Cancellation_rate_pct=('is_cancelled', lambda s: round(s.mean() * 100, 1))
        ).sort_values('Bookings', ascending=False)
        countries.index = [COUNTRY_NAMES.get(c, c) for c in countries.index]
        st.dataframe(countries)

# ==========================================================
# TAB 2 - BOOKING INPUTS AND CANCELLATION PREDICTION
# ==========================================================
with tab_pred:
    st.subheader('Enter booking characteristics')
    cats = info['categories']
    stats = info['num_stats']
    modes = info['modes']

    def pick(label, col, **kwargs):
        # Default to the most common value in the training data
        options = cats[col]
        default = options.index(modes[col]) if modes.get(col) in options else 0
        return st.selectbox(label, options, index=default, **kwargs)

    with st.form('booking_form'):
        col1, col2, col3 = st.columns(3)
        with col1:
            hotel = pick('Hotel', 'hotel')
            booking_date = st.date_input('Booking date', value=date.today())
            arrival = st.date_input('Arrival date', value=date.today() + timedelta(days=60))
            weekend_nights = st.number_input('Weekend nights', 0, 20, 1)
            week_nights = st.number_input('Week nights', 0, 50, 2)
            adults = st.number_input('Adults', 0, 10, 2)
            children = st.number_input('Children', 0, 10, 0)
            babies = st.number_input('Babies', 0, 10, 0)
        with col2:
            meal = pick('Meal plan (BB = bed & breakfast, HB = half board, FB = full board, SC = no meal)', 'meal')
            country = pick('Guest country', 'country_grp', format_func=lambda c: COUNTRY_NAMES.get(c, c))
            market_segment = pick('Market segment', 'market_segment')
            distribution_channel = pick('Distribution channel', 'distribution_channel')
            customer_type = pick('Customer type', 'customer_type')
            deposit_type = pick('Deposit type', 'deposit_type')
            reserved_room_type = pick('Reserved room type', 'reserved_room_type')
            adr = st.number_input('Average daily rate (€)', min_value=0.0,
                                  max_value=float(stats['adr']['max']),
                                  value=float(round(stats['adr']['median'], 2)))
        with col3:
            special_requests = st.number_input('Special requests', 0, 5, 0)
            parking = st.number_input('Car parking spaces required', 0, 3, 0)
            booking_changes = st.number_input('Booking changes', 0, 20, 0)
            prev_cancel = st.number_input('Previous cancellations', 0, 30, 0)
            prev_not_cancel = st.number_input('Previous bookings not cancelled', 0, 80, 0)
            repeated = st.selectbox('Repeated guest?', ['No', 'Yes'])
            waiting = st.number_input('Days on waiting list', 0, 400, 0)
            via_agent = st.selectbox('Booked through a travel agent?', ['Yes', 'No'])
            via_company = st.selectbox('Booked through a company?', ['No', 'Yes'])
        submitted = st.form_submit_button('🔍 Predict cancellation')

    if submitted:
        lead_time = (arrival - booking_date).days
        total_nights = weekend_nights + week_nights
        problems = []
        if lead_time < 0:
            problems.append('Arrival date must be on or after the booking date.')
        if total_nights == 0:
            problems.append('The stay must be at least one night.')
        if adults + children + babies == 0:
            problems.append('The booking must have at least one guest.')

        if problems:
            for p in problems:
                st.error(p)
        else:
            if lead_time > stats['lead_time']['max']:
                st.warning(f"Lead time of {lead_time} days is longer than any booking the model was "
                           f"trained on ({int(stats['lead_time']['max'])} days); the estimate is less reliable.")

            booking = {
                'hotel': hotel, 'arrival_date_month': MONTHS[arrival.month - 1], 'meal': meal,
                'country_grp': country, 'market_segment': market_segment,
                'distribution_channel': distribution_channel, 'reserved_room_type': reserved_room_type,
                'deposit_type': deposit_type, 'customer_type': customer_type,
                'lead_time': lead_time, 'arrival_date_week_number': arrival.isocalendar()[1],
                'arrival_date_day_of_month': arrival.day, 'stays_in_weekend_nights': weekend_nights,
                'stays_in_week_nights': week_nights, 'adults': adults, 'children': children,
                'babies': babies, 'is_repeated_guest': 1 if repeated == 'Yes' else 0,
                'previous_cancellations': prev_cancel, 'previous_bookings_not_canceled': prev_not_cancel,
                'booking_changes': booking_changes, 'days_in_waiting_list': waiting, 'adr': adr,
                'required_car_parking_spaces': parking, 'total_of_special_requests': special_requests,
                'has_agent': 1 if via_agent == 'Yes' else 0, 'has_company': 1 if via_company == 'Yes' else 0
            }
            input_df = pd.DataFrame([booking])

            # Same preprocessing as training: dummy encoding, then align to the training columns
            X_pred = pd.get_dummies(input_df, columns=info['cat_features'], dtype=int)
            X_pred = X_pred.reindex(columns=feature_cols, fill_value=0)

            prob = float(model.predict_proba(X_pred)[0][1])
            threshold = info['threshold']
            if prob >= 0.7:
                risk = 'Very high'
            elif prob >= threshold:
                risk = 'High'
            elif prob >= 0.3:
                risk = 'Moderate'
            else:
                risk = 'Low'

            st.session_state['last_prediction'] = {'prob': prob, 'risk': risk, 'booking': booking,
                                                   'total_nights': total_nights}

            st.divider()
            r1, r2, r3, r4 = st.columns(4)
            r1.metric('Prediction', '❌ Cancel' if prob >= threshold else '✅ Stay')
            r2.metric('Cancellation probability', f"{prob:.1%}")
            r3.metric('Risk level', risk)
            r4.metric('Revenue at risk', f"€{adr * total_nights * prob:,.0f}",
                      help='Booking value (rate × nights) × cancellation probability')
            st.progress(min(prob, 1.0))
            if prob >= threshold:
                st.error(f'⚠️ This booking is predicted to be cancelled (probability {prob:.1%}).')
            else:
                st.success(f'✅ This booking is predicted to be kept (probability of cancellation {prob:.1%}).')
            st.caption(f"Model: {info['model_name']} trained on {info['training_data']} data | "
                       f"lead time {lead_time} days | a booking is flagged when the probability is "
                       f"{threshold:.0%} or more. See the Recommendations tab for suggested actions.")
            with st.expander('Booking data sent to the model'):
                st.dataframe(input_df.T.rename(columns={0: 'Value'}).astype(str))

# ==========================================================
# TAB 3 - SELECTED MODEL AND PERFORMANCE METRICS
# ==========================================================
with tab_perf:
    st.subheader(f"Selected model: {info['model_name']} (trained on {info['training_data']} data)")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric('Accuracy', f"{metrics['Accuracy']:.1%}")
    m2.metric('Precision', f"{metrics['Precision']:.1%}")
    m3.metric('Recall', f"{metrics['Recall']:.1%}")
    m4.metric('F1 score', f"{metrics['F1 Score']:.3f}")
    m5.metric('ROC-AUC', f"{metrics['ROC-AUC']:.3f}")
    st.caption(f"Evaluated on {info['test_rows']:,} real bookings held out from training. "
               f"Baseline accuracy (always predicting 'not cancelled'): {info['baseline_accuracy']:.1%}.")

    st.subheader('All models compared (same original test set)')
    comp = pd.DataFrame(info['comparison'])
    st.dataframe(comp.set_index(['Model', 'Training Data']).round(3))
    st.info('Models trained only on SDV synthetic bookings scored clearly lower on real bookings, '
            'so the app uses the model trained on original data. Synthetic data is useful for '
            'testing and sharing, but not as a replacement for real training data here.')

    st.subheader('Top cancellation drivers (feature importance)')
    st.bar_chart(pd.Series(info['feature_importance']).sort_values(ascending=False), horizontal=True)

# ==========================================================
# TAB 4 - BUSINESS RECOMMENDATIONS FOR RESERVATION MANAGERS
# ==========================================================
with tab_rec:
    st.subheader('Actions for the last predicted booking')
    last = st.session_state.get('last_prediction')
    if last is None:
        st.info('Make a prediction in the 🔮 Predict Cancellation tab to see booking-specific actions.')
    else:
        b = last['booking']
        st.write(f"Cancellation probability **{last['prob']:.1%}** - risk level **{last['risk']}**")
        actions = []
        if last['prob'] >= info['threshold']:
            actions.append('📞 Contact the guest to reconfirm the stay, and include the booking in the overbooking buffer for these dates.')
            if b['deposit_type'] == 'No Deposit':
                actions.append('💳 Ask for a deposit or partial prepayment, or offer a small discount for switching to a non-refundable rate.')
        else:
            actions.append('✅ Low risk: treat as a firm booking for room allocation; suitable for upgrade or loyalty offers.')
        if b['lead_time'] > 90:
            actions.append('📅 Booked far in advance: send reminders at 30 and 7 days before arrival with a clear cancellation deadline.')
        if b['total_of_special_requests'] == 0:
            actions.append('✉️ No special requests yet: send a pre-arrival email offering room preferences, transfers or dining. Guests who personalise their stay cancel less.')
        if b['market_segment'] == 'Online TA':
            actions.append('🌐 Online travel agent booking: invite the guest to re-book directly with a direct-booking perk (free breakfast, late checkout).')
        if b['previous_cancellations'] > 0:
            actions.append('⚠️ Guest has cancelled before: apply the standard deposit policy and reconfirm closer to arrival.')
        for a in actions:
            st.write('- ' + a)

    st.subheader('Recommendations for hotel reservation managers')
    overall = data['is_cancelled'].mean()
    by_hotel = data.groupby('hotel')['is_cancelled'].mean()
    lead = data.groupby('lead_band', observed=True)['is_cancelled'].mean()
    seg = data.groupby('market_segment')['is_cancelled'].mean().sort_values(ascending=False)
    req = data.groupby(data['total_of_special_requests'] > 0)['is_cancelled'].mean()
    park = data.groupby(data['required_car_parking_spaces'] > 0)['is_cancelled'].mean()
    monthly_rate = data.groupby('arrival_date_month')['is_cancelled'].mean()
    peak_month = monthly_rate.idxmax()

    st.markdown(f"""
1. **Plan room inventory with controlled overbooking.** {overall:.1%} of bookings are cancelled
   (City Hotel {by_hotel.get('City Hotel', 0):.1%}, Resort Hotel {by_hotel.get('Resort Hotel', 0):.1%}).
   Use this model to score upcoming bookings each day and set an overbooking buffer per date from the
   expected number of cancellations. Start cautiously and review walk-away (overbooked) guests every month.
2. **Tighten policy for long lead-time bookings.** Bookings made 180+ days ahead cancel
   {lead.iloc[-1]:.1%} of the time vs {lead.iloc[0]:.1%} for bookings within 7 days. Ask for a deposit or
   prepayment on long lead-time, high-risk bookings, and reconfirm them 30 and 7 days before arrival.
3. **Reduce dependence on high-cancellation channels.** {seg.index[0]} has the highest cancellation rate
   ({seg.iloc[0]:.1%}). Offer direct-booking benefits and loyalty points to move these guests to direct
   channels, and negotiate stricter cancellation terms with agents.
4. **Engage guests before arrival.** Bookings with at least one special request cancel {req.get(True, 0):.1%} vs
   {req.get(False, 0):.1%} without, and bookings needing parking cancel {park.get(True, 0):.1%}. Pre-arrival
   emails offering room preferences, parking, transfers and dining increase commitment.
5. **Make revenue planning risk-adjusted.** Forecast revenue from expected stays
   (booking value × (1 - cancellation probability)) instead of total bookings, and plan staffing and
   purchasing from that number. {peak_month} has the highest cancellation rate, so plan that month most carefully.
6. **Focus staff effort on the riskiest bookings.** Each morning, export the bookings with probability above
   {info['threshold']:.0%} and assign them for reconfirmation calls. Low-risk bookings need no action.
7. **Keep the model current.** Retrain on new real booking data every quarter. Use SDV synthetic data
   only for testing and sharing, because models trained on it predicted real cancellations much worse.
""")
