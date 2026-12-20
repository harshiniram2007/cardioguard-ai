import streamlit as st, pandas as pd, numpy as np, sqlite3, hashlib, os, json, io, re, datetime as dt
from deep_translator import GoogleTranslator
from gtts import gTTS
import speech_recognition as sr
from cryptography.fernet import Fernet
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score
from fpdf import FPDF

st.set_page_config(page_title="CardioGuard AI", page_icon="❤️", layout="wide")
S = st.session_state
now = lambda: dt.datetime.now().strftime("%Y-%m-%d %H:%M")

# ---------- languages, backgrounds, voice ----------
LANGS = {"English": ("en", "en-IN"), "தமிழ் (Tamil)": ("ta", "ta-IN"), "हिन्दी (Hindi)": ("hi", "hi-IN")}
# Built-in translations (Tamil, Hindi) so the language switch works offline
TXT = {
"Account created. Please log in.": ("கணக்கு உருவாக்கப்பட்டது. தயவுசெய்து உள்நுழையவும்.", "खाता बन गया। कृपया लॉग इन करें।"),
"Add reminder": ("நினைவூட்டலைச் சேர்", "रिमाइंडर जोड़ें"),
"Age": ("வயது", "आयु"),
"Aim for about 150 minutes a week of brisk walking or similar exercise.": ("வாரத்திற்கு சுமார் 150 நிமிடங்கள் வேகமான நடைப்பயிற்சி அல்லது அதுபோன்ற உடற்பயிற்சி செய்யுங்கள்.", "सप्ताह में लगभग 150 मिनट तेज़ चलना या ऐसा ही व्यायाम करें।"),
"All readings within normal patterns.": ("அனைத்து அளவீடுகளும் இயல்பான வரம்பில் உள்ளன.", "सभी रीडिंग सामान्य सीमा में हैं।"),
"Analyse my risk": ("என் ஆபத்தைப் பகுப்பாய்வு செய்", "मेरे जोखिम का विश्लेषण करें"),
"Analytics": ("பகுப்பாய்வு", "विश्लेषण"),
"Analytics and model quality": ("பகுப்பாய்வு மற்றும் மாதிரி தரம்", "विश्लेषण और मॉडल की गुणवत्ता"),
"Appointment id": ("சந்திப்பு எண்", "अपॉइंटमेंट आईडी"),
"Appointments": ("சந்திப்புகள்", "अपॉइंटमेंट"),
"Audit log": ("தணிக்கைப் பதிவு", "ऑडिट लॉग"),
"BMI": ("உடல் நிறை குறியீடு (BMI)", "बीएमआई (BMI)"),
"BMI is 25 or more: aim for gradual weight loss with a calorie-controlled diet.": ("BMI 25 அல்லது அதற்கு மேல்: கலோரி கட்டுப்பாட்டு உணவுடன் படிப்படியாக எடையைக் குறையுங்கள்.", "बीएमआई 25 या अधिक है: कैलोरी-नियंत्रित आहार के साथ धीरे-धीरे वज़न घटाएँ।"),
"Blood pressure is high: cut salt, monitor daily, take prescribed medicines on time.": ("இரத்த அழுத்தம் அதிகமாக உள்ளது: உப்பைக் குறைத்து, தினமும் கண்காணித்து, மருந்துகளை நேரத்தில் எடுத்துக்கொள்ளுங்கள்.", "रक्तचाप अधिक है: नमक कम करें, रोज़ जाँच करें और दवाइयाँ समय पर लें।"),
"Book": ("பதிவு செய்", "बुक करें"),
"CSV": ("CSV", "CSV"),
"Cardiologist": ("இதய நிபுணர்", "हृदय रोग विशेषज्ञ"),
"Change admin password": ("நிர்வாகி கடவுச்சொல்லை மாற்று", "एडमिन पासवर्ड बदलें"),
"Chest pain type (0-3)": ("நெஞ்சு வலி வகை (0-3)", "सीने के दर्द का प्रकार (0-3)"),
"Cholesterol (mg/dl)": ("கொலஸ்ட்ரால் (mg/dl)", "कोलेस्ट्रॉल (mg/dl)"),
"Cholesterol is high: low saturated-fat diet, more fibre, ask your doctor about a lipid panel.": ("கொலஸ்ட்ரால் அதிகம்: கொழுப்பு குறைந்த உணவு, அதிக நார்ச்சத்து; இரத்த கொழுப்புப் பரிசோதனை பற்றி மருத்துவரிடம் கேளுங்கள்.", "कोलेस्ट्रॉल अधिक है: कम संतृप्त वसा वाला आहार, अधिक फाइबर लें और लिपिड जाँच के बारे में डॉक्टर से पूछें।"),
"Choose password (8+ chars)": ("கடவுச்சொல்லைத் தேர்வு செய்யுங்கள் (8+ எழுத்துகள்)", "पासवर्ड चुनें (8+ अक्षर)"),
"Choose username": ("பயனர் பெயரைத் தேர்வு செய்யுங்கள்", "यूज़रनेम चुनें"),
"Command not recognised. Try: health check, monitoring, reports, consultations, notifications, or my risk.": ("கட்டளை புரியவில்லை. முயற்சிக்கவும்: health check, monitoring, reports, consultations, notifications அல்லது my risk.", "आदेश समझ नहीं आया। कहें: health check, monitoring, reports, consultations, notifications या my risk।"),
"Consultations": ("மருத்துவ ஆலோசனைகள்", "परामर्श"),
"Create": ("உருவாக்கு", "बनाएँ"),
"Create account": ("கணக்கை உருவாக்கு", "खाता बनाएँ"),
"Created": ("உருவாக்கப்பட்டது", "बन गया"),
"Cross-validated accuracy": ("குறுக்கு சரிபார்ப்புத் துல்லியம்", "क्रॉस-वैलिडेटेड सटीकता"),
"Current medications": ("தற்போதைய மருந்துகள்", "वर्तमान दवाइयाँ"),
"Data source": ("தரவு மூலம்", "डेटा स्रोत"),
"Decision-support tool trained on public data. Not a medical diagnosis; consult a doctor.": ("பொதுத் தரவில் பயிற்றுவிக்கப்பட்ட முடிவு ஆதரவுக் கருவி. இது மருத்துவ நோயறிதல் அல்ல; மருத்துவரை அணுகவும்.", "सार्वजनिक डेटा पर प्रशिक्षित निर्णय-सहायता उपकरण। यह चिकित्सीय निदान नहीं है; डॉक्टर से परामर्श लें।"),
"Delete": ("நீக்கு", "हटाएँ"),
"Delete username": ("நீக்க வேண்டிய பயனர் பெயர்", "हटाने के लिए यूज़रनेम"),
"Disease prevalence": ("நோய் பரவல்", "रोग का प्रसार"),
"Doctor consultations": ("மருத்துவர் ஆலோசனைகள்", "डॉक्टर परामर्श"),
"Download PDF report": ("PDF அறிக்கையைப் பதிவிறக்கு", "PDF रिपोर्ट डाउनलोड करें"),
"Download latest report": ("சமீபத்திய அறிக்கையைப் பதிவிறக்கு", "नवीनतम रिपोर्ट डाउनलोड करें"),
"Exercise angina": ("உடற்பயிற்சி நெஞ்சுவலி", "व्यायाम से एंजाइना"),
"Exercise days/week": ("வாரத்தில் உடற்பயிற்சி நாட்கள்", "सप्ताह में व्यायाम के दिन"),
"Exercise-induced angina: see a cardiologist for a stress test.": ("உடற்பயிற்சியால் நெஞ்சுவலி: அழுத்தப் பரிசோதனைக்கு இதய நிபுணரைச் சந்தியுங்கள்.", "व्यायाम से होने वाला एंजाइना: स्ट्रेस टेस्ट के लिए हृदय रोग विशेषज्ञ से मिलें।"),
"Family history of heart disease": ("இதய நோயின் குடும்ப வரலாறு", "हृदय रोग का पारिवारिक इतिहास"),
"Fasting sugar > 120": ("வெறும் வயிற்று சர்க்கரை > 120", "खाली पेट शुगर > 120"),
"Fasting sugar above 120 mg/dl: check HbA1c and limit refined sugar.": ("வெறும் வயிற்று சர்க்கரை 120 mg/dl-க்கு மேல்: HbA1c பரிசோதனை செய்து, சுத்திகரிக்கப்பட்ட சர்க்கரையைக் குறையுங்கள்.", "खाली पेट शुगर 120 mg/dl से अधिक: HbA1c जाँच कराएँ और रिफाइंड शुगर कम करें।"),
"Fill every field, use 8+ characters, and give consent.": ("அனைத்து புலங்களையும் நிரப்புங்கள், 8+ எழுத்துகள் பயன்படுத்துங்கள், ஒப்புதல் அளியுங்கள்.", "सभी फ़ील्ड भरें, 8+ अक्षर रखें और सहमति दें।"),
"First admin login: admin / Admin@123 (change it under Admin > Users).": ("முதல் நிர்வாகி உள்நுழைவு: admin / Admin@123 (Admin > Users-ல் மாற்றவும்).", "पहला एडमिन लॉगिन: admin / Admin@123 (Admin > Users में बदलें)।"),
"Full name": ("முழு பெயர்", "पूरा नाम"),
"Health check": ("உடல்நலப் பரிசோதனை", "स्वास्थ्य जाँच"),
"I consent to my health data being stored encrypted and analysed by AI.": ("என் உடல்நலத் தரவு குறியாக்கம் செய்யப்பட்டுச் சேமிக்கப்படவும் AI மூலம் பகுப்பாய்வு செய்யப்படவும் ஒப்புக்கொள்கிறேன்.", "मैं अपने स्वास्थ्य डेटा को एन्क्रिप्ट करके सहेजने और AI द्वारा विश्लेषण करने की सहमति देता/देती हूँ।"),
"Import from EHR export or wearable summary (CSV with the 13 model columns)": ("EHR ஏற்றுமதி அல்லது அணியக்கூடிய சாதனச் சுருக்கத்திலிருந்து இறக்குமதி (13 மாதிரி நெடுவரிசைகளுடன் CSV)", "EHR एक्सपोर्ट या वियरेबल सारांश से आयात करें (13 मॉडल कॉलम वाली CSV)"),
"Include an abnormal episode": ("ஒரு அசாதாரண நிகழ்வைச் சேர்", "एक असामान्य घटना शामिल करें"),
"Invalid username or password": ("தவறான பயனர் பெயர் அல்லது கடவுச்சொல்", "अमान्य यूज़रनेम या पासवर्ड"),
"Lifestyle/vital correlations with disease": ("நோயுடன் வாழ்க்கைமுறை/உடல் அளவீடுகளின் தொடர்பு", "रोग के साथ जीवनशैली/वाइटल्स का सहसंबंध"),
"Listen to this result": ("இந்த முடிவைக் கேளுங்கள்", "यह परिणाम सुनें"),
"Login": ("உள்நுழை", "लॉग इन"),
"Logout": ("வெளியேறு", "लॉग आउट"),
"Main factors raising your risk": ("உங்கள் ஆபத்தை அதிகரிக்கும் முக்கிய காரணிகள்", "आपका जोखिम बढ़ाने वाले मुख्य कारक"),
"Major vessels (0-4)": ("முக்கிய இரத்தக் குழாய்கள் (0-4)", "प्रमुख रक्त वाहिकाएँ (0-4)"),
"Max heart rate": ("அதிகபட்ச இதயத் துடிப்பு", "अधिकतम हृदय गति"),
"Medication adherence: take medicines at the same time daily and set reminders under Notifications.": ("மருந்துகளை தினமும் ஒரே நேரத்தில் எடுத்துக்கொள்ளுங்கள்; அறிவிப்புகள் பகுதியில் நினைவூட்டல்களை அமையுங்கள்.", "दवाइयाँ रोज़ एक ही समय पर लें और सूचनाएँ पेज पर रिमाइंडर सेट करें।"),
"Menu": ("பட்டியல்", "मेनू"),
"Monitoring": ("கண்காணிப்பு", "निगरानी"),
"My patients": ("என் நோயாளிகள்", "मेरे मरीज़"),
"My records and trends": ("என் பதிவுகள் மற்றும் போக்குகள்", "मेरे रिकॉर्ड और रुझान"),
"Name": ("பெயர்", "नाम"),
"New password for admin": ("நிர்வாகிக்கான புதிய கடவுச்சொல்", "एडमिन का नया पासवर्ड"),
"No doctors registered yet. Ask the admin to add one.": ("இன்னும் மருத்துவர்கள் பதிவு செய்யப்படவில்லை. நிர்வாகியிடம் சேர்க்கச் சொல்லுங்கள்.", "अभी कोई डॉक्टर पंजीकृत नहीं है। एडमिन से जोड़ने को कहें।"),
"No patients have booked with you yet.": ("இதுவரை எந்த நோயாளியும் உங்களிடம் பதிவு செய்யவில்லை.", "अभी तक किसी मरीज़ ने आपके साथ बुकिंग नहीं की है।"),
"No records yet.": ("இன்னும் பதிவுகள் இல்லை.", "अभी कोई रिकॉर्ड नहीं है।"),
"No records.": ("பதிவுகள் இல்லை.", "कोई रिकॉर्ड नहीं।"),
"Notifications": ("அறிவிப்புகள்", "सूचनाएँ"),
"Notifications and reminders": ("அறிவிப்புகள் மற்றும் நினைவூட்டல்கள்", "सूचनाएँ और रिमाइंडर"),
"Password": ("கடவுச்சொல்", "पासवर्ड"),
"Patient": ("நோயாளி", "मरीज़"),
"Real-time monitoring and anomaly detection": ("நேரடி கண்காணிப்பு மற்றும் அசாதாரண கண்டறிதல்", "रियल-टाइम निगरानी और असामान्यता की पहचान"),
"Recommendations": ("பரிந்துரைகள்", "सिफ़ारिशें"),
"Record": ("பதிவு", "रिकॉर्ड"),
"Record a command such as 'health check', 'monitoring', 'reports', 'my risk', or 'age 55 blood pressure 130 cholesterol 240 heart rate 150'. Choose your language in the sidebar.": ("ஒரு கட்டளையைப் பதிவு செய்யுங்கள்: 'health check', 'monitoring', 'reports', 'my risk', அல்லது 'age 55 blood pressure 130 cholesterol 240 heart rate 150'. பக்கப்பட்டியில் உங்கள் மொழியைத் தேர்வு செய்யுங்கள்.", "कोई आदेश रिकॉर्ड करें, जैसे 'health check', 'monitoring', 'reports', 'my risk', या 'age 55 blood pressure 130 cholesterol 240 heart rate 150'। साइडबार में अपनी भाषा चुनें।"),
"Records & trends": ("பதிவுகள் & போக்குகள்", "रिकॉर्ड और रुझान"),
"Register (patients)": ("பதிவு (நோயாளிகள்)", "पंजीकरण (मरीज़)"),
"Registered patients (latest assessment)": ("பதிவுசெய்த நோயாளிகள் (சமீபத்திய மதிப்பீடு)", "पंजीकृत मरीज़ (नवीनतम आकलन)"),
"Reminder (medication, check-up...)": ("நினைவூட்டல் (மருந்து, பரிசோதனை...)", "रिमाइंडर (दवा, जाँच...)"),
"Reminder: your monthly heart check-up is due.": ("நினைவூட்டல்: உங்கள் மாதாந்திர இதயப் பரிசோதனைக்கான நேரம் வந்துவிட்டது.", "रिमाइंडर: आपकी मासिक हृदय जाँच का समय हो गया है।"),
"Reports": ("அறிக்கைகள்", "रिपोर्ट"),
"Requested": ("கோரப்பட்டது", "अनुरोध किया गया"),
"Resting BP (mm Hg)": ("ஓய்வு இரத்த அழுத்தம் (mm Hg)", "आराम की अवस्था में रक्तचाप (mm Hg)"),
"Resting ECG (0-2)": ("ஓய்வு ECG (0-2)", "आराम की अवस्था में ECG (0-2)"),
"Risk score": ("ஆபத்து மதிப்பெண்", "जोखिम स्कोर"),
"Role": ("பங்கு", "भूमिका"),
"Run a health check first.": ("முதலில் உடல்நலப் பரிசோதனை செய்யுங்கள்.", "पहले स्वास्थ्य जाँच करें।"),
"ST depression": ("ST தாழ்வு", "ST डिप्रेशन"),
"ST slope (0-2)": ("ST சரிவு (0-2)", "ST ढलान (0-2)"),
"Set status": ("நிலையை அமை", "स्थिति सेट करें"),
"Sex": ("பாலினம்", "लिंग"),
"Share my latest AI report with the doctor": ("என் சமீபத்திய AI அறிக்கையை மருத்துவருடன் பகிர்", "मेरी नवीनतम AI रिपोर्ट डॉक्टर के साथ साझा करें"),
"Sleep 7-8 hours; short sleep raises blood pressure.": ("7-8 மணி நேரம் தூங்குங்கள்; குறைந்த தூக்கம் இரத்த அழுத்தத்தை அதிகரிக்கும்.", "7-8 घंटे सोएँ; कम नींद रक्तचाप बढ़ाती है।"),
"Sleep hours": ("தூக்க நேரம்", "नींद के घंटे"),
"Smoker": ("புகைப்பிடிப்பவர்", "धूम्रपान करने वाला"),
"Sorry, I could not understand. Please try again.": ("மன்னிக்கவும், புரியவில்லை. மீண்டும் முயற்சி செய்யுங்கள்.", "क्षमा करें, मैं समझ नहीं पाया। कृपया फिर कोशिश करें।"),
"Stop smoking; it is one of the largest modifiable heart risks.": ("புகைப்பிடிப்பதை நிறுத்துங்கள்; இது இதய ஆபத்தை அதிகரிக்கும் மிகப்பெரிய மாற்றக்கூடிய காரணங்களில் ஒன்று.", "धूम्रपान बंद करें; यह हृदय जोखिम के सबसे बड़े बदले जा सकने वाले कारणों में से एक है।"),
"Stream 60 minutes of readings": ("60 நிமிட அளவீடுகளை ஒளிபரப்பு", "60 मिनट की रीडिंग स्ट्रीम करें"),
"Tap the microphone, speak, then stop": ("மைக்கை அழுத்தி, பேசி, பின்னர் நிறுத்துங்கள்", "माइक्रोफ़ोन दबाएँ, बोलें, फिर रोकें"),
"Thal (0-3)": ("தால் (0-3)", "थैल (0-3)"),
"Training patients": ("பயிற்சித் தரவு நோயாளிகள்", "प्रशिक्षण के मरीज़"),
"Trends in training data": ("பயிற்சித் தரவில் போக்குகள்", "प्रशिक्षण डेटा में रुझान"),
"Type": ("வகை", "प्रकार"),
"Update": ("புதுப்பி", "अपडेट करें"),
"Updated": ("புதுப்பிக்கப்பட்டது", "अपडेट हो गया"),
"User management": ("பயனர் மேலாண்மை", "उपयोगकर्ता प्रबंधन"),
"Username": ("பயனர் பெயர்", "यूज़रनेम"),
"Username taken": ("பயனர் பெயர் ஏற்கனவே உள்ளது", "यूज़रनेम पहले से मौजूद है"),
"Users": ("பயனர்கள்", "उपयोगकर्ता"),
"Voice assistant": ("குரல் உதவியாளர்", "वॉइस असिस्टेंट"),
"When (e.g. daily 8 AM)": ("எப்போது (எ.கா. தினமும் காலை 8)", "कब (जैसे रोज़ सुबह 8 बजे)"),
"heart_clean.csv not found next to app.py": ("app.py அருகில் heart_clean.csv கிடைக்கவில்லை", "app.py के पास heart_clean.csv नहीं मिली"),
"none stand out": ("குறிப்பிடத்தக்கவை இல்லை", "कोई विशेष नहीं"),
"risk": ("ஆபத்து", "जोखिम"),
"Low risk": ("குறைந்த ஆபத்து", "कम जोखिम"), "Moderate risk": ("மிதமான ஆபத்து", "मध्यम जोखिम"), "High risk": ("அதிக ஆபத்து", "उच्च जोखिम"),
"Low": ("குறைவு", "कम"), "Moderate": ("மிதமான", "मध्यम"), "High": ("அதிகம்", "उच्च"),
"Female": ("பெண்", "महिला"), "Male": ("ஆண்", "पुरुष"),
"Virtual": ("ஆன்லைன்", "वर्चुअल"), "In-person": ("நேரில்", "व्यक्तिगत"),
"Confirmed": ("உறுதிசெய்யப்பட்டது", "पुष्ट"), "Completed": ("முடிந்தது", "पूर्ण"), "Cancelled": ("ரத்து செய்யப்பட்டது", "रद्द"),
"Simulated wearable": ("உருவகப்படுத்தப்பட்ட அணிகலன்", "सिम्युलेटेड वियरेबल"),
"Upload CSV (heart_rate,systolic,diastolic)": ("CSV பதிவேற்று (heart_rate,systolic,diastolic)", "CSV अपलोड करें (heart_rate,systolic,diastolic)"),
"Your heart risk score is {n} percent, {l}.": ("உங்கள் இதய ஆபத்து மதிப்பெண் {n} சதவீதம், {l}.", "आपका हृदय जोखिम स्कोर {n} प्रतिशत है, {l}।"),
"Your latest heart risk score is {n} percent, {l}.": ("உங்கள் சமீபத்திய இதய ஆபத்து மதிப்பெண் {n} சதவீதம், {l}.", "आपका नवीनतम हृदय जोखिम स्कोर {n} प्रतिशत है, {l}।"),
}
LC = lambda: LANGS.get(S.get("lang", "English"), LANGS["English"])
@st.cache_data(show_spinner=False)
def _tr(s, code): return GoogleTranslator(source="en", target=code).translate(s)
def tr(s):
    c = LC()[0]
    if c == "en" or not re.search(r"[A-Za-z]", s): return s
    if s in TXT: return TXT[s][0 if c == "ta" else 1]
    try: return _tr(s, c) or s
    except Exception: return s
def style():
    ecg = ("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='520' height='110'><polyline fill='none' stroke='%230e7490' "
           "stroke-width='2.4' stroke-linejoin='round' stroke-linecap='round' points='0,58 120,58 150,58 168,22 188,96 206,58 300,58 330,58 346,38 364,74 380,58 520,58'/></svg>")
    plus = ("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='64' height='64'><path d='M32 25v14M25 32h14' stroke='%230e7490' "
            "stroke-opacity='.07' stroke-width='2' stroke-linecap='round' fill='none'/></svg>")
    css = """<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    .stApp, .stMarkdown, p, label, input, textarea, button, h1, h2, h3, h4 {font-family:'Inter','Segoe UI',system-ui,sans-serif;}
    .stApp{color:#0b2a3b;background-attachment:fixed;
      background:
        radial-gradient(900px 520px at 6% -8%, rgba(45,190,200,.20), transparent 62%),
        radial-gradient(820px 520px at 102% 2%, rgba(59,130,246,.13), transparent 58%),
        radial-gradient(760px 520px at 50% 112%, rgba(20,184,166,.13), transparent 62%),
        url("PLUSDATA"),
        linear-gradient(180deg,#fbfdff 0%,#eef7fb 100%);}
    .stApp::after{content:"";position:fixed;left:0;right:0;bottom:0;height:110px;pointer-events:none;z-index:0;opacity:.16;
      background:url("ECGDATA") repeat-x bottom left;}
    .stApp::before{content:"";position:fixed;right:0;top:64px;width:52%;height:110px;pointer-events:none;z-index:0;opacity:.07;
      background:url("ECGDATA") repeat-x top right;}
    [data-testid="stHeader"]{background:transparent;}
    .block-container{position:relative;z-index:1;max-width:1100px;padding:2.2rem 2.8rem 3rem;margin-top:1.2rem;
      background:rgba(255,255,255,.72);backdrop-filter:blur(14px);-webkit-backdrop-filter:blur(14px);
      border:1px solid rgba(255,255,255,.9);border-radius:22px;
      box-shadow:0 10px 40px rgba(14,116,144,.10),0 1px 0 rgba(255,255,255,.8) inset;}
    section[data-testid="stSidebar"]{z-index:2;background:linear-gradient(180deg,rgba(255,255,255,.88),rgba(228,242,248,.92));
      backdrop-filter:blur(14px);border-right:1px solid rgba(14,116,144,.14);}
    h1{font-weight:700;letter-spacing:-.02em;color:#0b4f6c;}
    h2,h3{font-weight:600;letter-spacing:-.01em;color:#0e5f7a;}
    [data-testid="stMetric"]{background:linear-gradient(145deg,rgba(255,255,255,.92),rgba(232,246,250,.75));
      border:1px solid rgba(14,116,144,.14);border-radius:16px;padding:14px 18px;box-shadow:0 4px 18px rgba(14,116,144,.08);}
    [data-testid="stForm"],[data-testid="stExpander"]{background:rgba(255,255,255,.62);border:1px solid rgba(14,116,144,.14);
      border-radius:16px;backdrop-filter:blur(8px);box-shadow:0 3px 14px rgba(14,116,144,.06);}
    [data-testid="stAlert"]{border-radius:14px;border:1px solid rgba(14,116,144,.12);box-shadow:0 2px 10px rgba(14,116,144,.05);}
    [data-testid="stDataFrame"]{border:1px solid rgba(14,116,144,.14);border-radius:12px;overflow:hidden;}
    .stTextInput input,.stNumberInput input,div[data-baseweb="select"]>div{border-radius:10px;border:1px solid rgba(14,116,144,.20);
      background:rgba(255,255,255,.9);}
    .stTextInput input:focus,.stNumberInput input:focus{border-color:#0e9aa7;box-shadow:0 0 0 3px rgba(14,154,167,.15);}
    button[data-baseweb="tab"]{font-weight:500;color:#3d6577;}
    button[data-baseweb="tab"][aria-selected="true"]{color:#0b4f6c;font-weight:600;}
    [data-baseweb="tab-highlight"]{background:linear-gradient(90deg,#0e9aa7,#2b7fc4);height:3px;border-radius:3px;}
    .stButton>button,.stFormSubmitButton>button,.stDownloadButton>button{background:linear-gradient(135deg,#0e9aa7,#2b7fc4);
      color:#fff;border:0;border-radius:11px;font-weight:600;padding:.5rem 1.2rem;box-shadow:0 4px 14px rgba(43,127,196,.25);
      transition:transform .15s ease,box-shadow .15s ease;}
    .stButton>button:hover,.stFormSubmitButton>button:hover,.stDownloadButton>button:hover{transform:translateY(-1px);
      box-shadow:0 7px 20px rgba(43,127,196,.32);color:#fff;}
    [data-testid="stCaptionContainer"]{color:#5b7a8a;}
    hr{border-color:rgba(14,116,144,.12);}
    </style>"""
    st.markdown(css.replace("ECGDATA", ecg).replace("PLUSDATA", plus), unsafe_allow_html=True)
def prefs(loc):
    n = list(LANGS); k = "x" if loc is st else "s"
    S.lang = loc.selectbox("🌐 Language / மொழி / भाषा", n, index=n.index(S.get("lang", "English")), key="lang_" + k)
def speak(text):
    try:
        buf = io.BytesIO(); gTTS(text=text, lang=LC()[0]).write_to_fp(buf)
        st.caption("🔊 " + tr("Listen to this result")); st.audio(buf.getvalue(), format="audio/mp3")
    except Exception: st.caption("🔇 Voice output needs an internet connection.")
def listen(audio):
    r = sr.Recognizer()
    with sr.AudioFile(io.BytesIO(audio.getvalue())) as src: d = r.record(src)
    return r.recognize_google(d, language=LC()[1])
FIELDS = {"age": (r"age", 1, 120), "trestbps": (r"(?:blood pressure|pressure|bp)", 80, 220),
          "chol": (r"cholesterol", 100, 600), "thalach": (r"(?:heart rate|pulse|max)", 60, 220)}
def voice():
    st.header(tr("Voice assistant"))
    st.caption(tr("Record a command such as 'health check', 'monitoring', 'reports', 'my risk', or 'age 55 blood pressure 130 cholesterol 240 heart rate 150'. Choose your language in the sidebar."))
    a = st.audio_input(tr("Tap the microphone, speak, then stop"))
    if not a: return
    try: txt = listen(a)
    except Exception: st.error(tr("Sorry, I could not understand. Please try again.")); return
    st.write("🗣️ " + txt); low = txt.lower()
    nums = {}
    for k, (p, lo, hi) in FIELDS.items():
        m = re.search(p + r"\D{0,15}(\d+)", low)
        if m: nums[k] = max(lo, min(hi, int(m.group(1))))
    if nums:
        for k, v in nums.items(): S["f_" + k] = v
        S.goto = "Health check"; st.rerun()
    if "risk" in low or tr("risk").lower() in low:
        R = records(S.u)
        if R: speak(tr("Your latest heart risk score is {n} percent, {l}.").format(n=f"{R[-1][3]*100:.0f}", l=tr(lvl(R[-1][3]) + " risk")))
        else: st.info(tr("No records yet."))
        return
    for p in ["Health check", "Records & trends", "Monitoring", "Reports", "Consultations", "Notifications"]:
        if p.lower() in low or tr(p).lower() in low: S.goto = p; st.rerun()
    st.info(tr("Command not recognised. Try: health check, monitoring, reports, consultations, notifications, or my risk."))

# ---------- security: encrypted records, hashed passwords, audit log ----------
try: _k = st.secrets["FERNET_KEY"]
except Exception: _k = os.environ.get("FERNET_KEY")
if _k: F = Fernet(_k.encode())
else:
    if not os.path.exists("secret.key"): open("secret.key", "wb").write(Fernet.generate_key())
    F = Fernet(open("secret.key", "rb").read())
db = sqlite3.connect("cardio.db", check_same_thread=False)
def q(sql, a=(), one=False):
    c = db.execute(sql, a); db.commit(); r = c.fetchall()
    return (r[0] if r else None) if one else r
q("CREATE TABLE IF NOT EXISTS users(u TEXT PRIMARY KEY,pw TEXT,salt TEXT,role TEXT,name TEXT)")
q("CREATE TABLE IF NOT EXISTS rec(id INTEGER PRIMARY KEY AUTOINCREMENT,u TEXT,ts TEXT,data BLOB,risk REAL)")
q("CREATE TABLE IF NOT EXISTS appt(id INTEGER PRIMARY KEY AUTOINCREMENT,pat TEXT,doc TEXT,whn TEXT,mode TEXT,shared INTEGER,status TEXT)")
q("CREATE TABLE IF NOT EXISTS note(id INTEGER PRIMARY KEY AUTOINCREMENT,u TEXT,ts TEXT,msg TEXT,kind TEXT)")
q("CREATE TABLE IF NOT EXISTS audit(ts TEXT,u TEXT,act TEXT)")
h = lambda p, s: hashlib.pbkdf2_hmac("sha256", p.encode(), bytes.fromhex(s), 100000).hex()
def add_user(u, p, role, name):
    s = os.urandom(16).hex(); q("INSERT INTO users VALUES(?,?,?,?,?)", (u, h(p, s), s, role, name))
try: _ap = st.secrets["ADMIN_PASSWORD"]
except Exception: _ap = os.environ.get("ADMIN_PASSWORD", "Admin@123")
DEFAULT_ADMIN = _ap == "Admin@123"
if not q("SELECT 1 FROM users WHERE u='admin'"): add_user("admin", _ap, "admin", "Administrator")
log = lambda a: q("INSERT INTO audit VALUES(?,?,?)", (now(), S.get("u", "-"), a))
notify = lambda u, m, k="alert": q("INSERT INTO note(u,ts,msg,kind) VALUES(?,?,?,?)", (u, now(), m, k))

# ---------- AI model ----------
COLS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal"]
@st.cache_resource
def train():
    df = pd.read_csv("heart_clean.csv").drop_duplicates().reset_index(drop=True)
    X, y = df[COLS], df["target"]
    flip = df.groupby("target").thalach.mean()[1] > df.groupby("target").thalach.mean()[0]  # auto-detect inverted labels
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5))
    m = VotingClassifier([("lr", lr), ("rf", RandomForestClassifier(300, min_samples_leaf=3, random_state=1)),
                          ("gb", GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=1))], voting="soft")
    acc = cross_val_score(m, X, y, cv=5).mean(); m.fit(X, y)
    lr2 = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5)).fit(X, y)
    return m, lr2, acc, flip, df
if not os.path.exists("heart_clean.csv"): st.error(tr("heart_clean.csv not found next to app.py")); st.stop()
M, LR, ACC, FLIP, DF = train()
def risk(v):
    p = M.predict_proba(pd.DataFrame([[v[c] for c in COLS]], columns=COLS))[0][1]
    return 1 - p if FLIP else p
def contrib(v):
    z = LR[0].transform(pd.DataFrame([[v[c] for c in COLS]], columns=COLS))[0] * LR[-1].coef_[0]
    return pd.Series(-z if FLIP else z, index=COLS).sort_values(ascending=False)
lvl = lambda p: "Low" if p < .33 else "Moderate" if p < .66 else "High"
def advice(d):
    a = []
    if d["chol"] > 240: a.append("Cholesterol is high: low saturated-fat diet, more fibre, ask your doctor about a lipid panel.")
    if d["trestbps"] >= 140: a.append("Blood pressure is high: cut salt, monitor daily, take prescribed medicines on time.")
    if d["fbs"] == 1: a.append("Fasting sugar above 120 mg/dl: check HbA1c and limit refined sugar.")
    if d.get("bmi", 22) >= 25: a.append("BMI is 25 or more: aim for gradual weight loss with a calorie-controlled diet.")
    if d.get("smoker"): a.append("Stop smoking; it is one of the largest modifiable heart risks.")
    if d.get("ex", 3) < 3: a.append("Aim for about 150 minutes a week of brisk walking or similar exercise.")
    if d.get("sleep", 7) < 6: a.append("Sleep 7-8 hours; short sleep raises blood pressure.")
    if d["exang"] == 1: a.append("Exercise-induced angina: see a cardiologist for a stress test.")
    a.append("Medication adherence: take medicines at the same time daily and set reminders under Notifications.")
    return a
def records(u):
    return [(i, ts, json.loads(F.decrypt(d)), r) for i, ts, d, r in q("SELECT id,ts,data,risk FROM rec WHERE u=? ORDER BY id", (u,))]
def pdf_report(name, d, p):
    pdf = FPDF(); pdf.add_page(); pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "CardioGuard AI - Heart Risk Report", new_x="LMARGIN", new_y="NEXT"); pdf.set_font("Helvetica", "", 11)
    c = contrib(d); c = c[c > 0].head(4)
    L = [f"Patient: {name}", f"Date: {now()}", f"Risk score: {p*100:.1f}% ({lvl(p)})", " ", "Vitals and history:"]
    L += [f"  {k}: {d[k]}" for k in COLS] + [f"  bmi: {d.get('bmi','-')}", " ", "Key contributing factors:"]
    L += [f"  - {k}" for k in c.index] + [" ", "Recommendations:"] + [f"  - {x}" for x in advice(d)]
    L += [" ", "Decision-support only. Not a medical diagnosis."]
    for l in L: pdf.multi_cell(0, 6, l.encode("latin-1", "replace").decode("latin-1"), new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())
def show_result(d, p):
    L = lvl(p); st.metric(tr("Risk score"), f"{p*100:.1f}%", tr(L))
    {"Low": st.success, "Moderate": st.warning, "High": st.error}[L](tr(L + " risk"))
    c = contrib(d); c = c[c > 0].head(4)
    st.write("**" + tr("Main factors raising your risk") + ":** " + (", ".join(c.index) if len(c) else tr("none stand out")))
    A = advice(d); st.write("**" + tr("Recommendations") + "**")
    for x in A: st.write("- " + tr(x))
    speak(tr("Your heart risk score is {n} percent, {l}.").format(n=f"{p*100:.0f}", l=tr(L + " risk")) + " " + " ".join(tr(x) for x in A[:2]))

# ---------- authentication ----------
def auth():
    st.title("❤️ CardioGuard AI")
    prefs(st)
    t1, t2 = st.tabs([tr("Login"), tr("Register (patients)")])
    with t1:
        u = st.text_input(tr("Username"), key="lu"); p = st.text_input(tr("Password"), type="password", key="lp")
        if st.button(tr("Login")):
            r = q("SELECT pw,salt,role,name FROM users WHERE u=?", (u,), True)
            if r and h(p, r[1]) == r[0]: S.u, S.role, S.name = u, r[2], r[3]; log("login"); st.rerun()
            else: st.error(tr("Invalid username or password"))
        if DEFAULT_ADMIN: st.caption(tr("First admin login: admin / Admin@123 (change it under Admin > Users)."))
    with t2:
        n = st.text_input(tr("Full name")); u2 = st.text_input(tr("Choose username")); p2 = st.text_input(tr("Choose password (8+ chars)"), type="password")
        ok = st.checkbox(tr("I consent to my health data being stored encrypted and analysed by AI."))
        if st.button(tr("Create account")):
            if not (n and u2 and len(p2) >= 8 and ok): st.error(tr("Fill every field, use 8+ characters, and give consent."))
            elif q("SELECT 1 FROM users WHERE u=?", (u2,)): st.error(tr("Username taken"))
            else: add_user(u2, p2, "patient", n); st.success(tr("Account created. Please log in."))

# ---------- patient pages ----------
def health_check():
    st.header(tr("Health check"))
    R = records(S.u)
    if not R or (dt.datetime.now() - dt.datetime.strptime(R[-1][1], "%Y-%m-%d %H:%M")).days > 30:
        st.warning(tr("Reminder: your monthly heart check-up is due."))
    with st.expander(tr("Import from EHR export or wearable summary (CSV with the 13 model columns)")):
        f = st.file_uploader(tr("CSV"), type="csv")
        if f:
            row = pd.read_csv(f).iloc[0]; d = {c: float(row[c]) for c in COLS}
            p = risk(d); q("INSERT INTO rec(u,ts,data,risk) VALUES(?,?,?,?)", (S.u, now(), F.encrypt(json.dumps(d).encode()), p))
            log("ehr import"); show_result(d, p)
    for k_, v_ in dict(f_age=50, f_trestbps=120, f_chol=200, f_thalach=150).items(): S.setdefault(k_, v_)
    with st.form("hc"):
        c = st.columns(3)
        v = dict(age=c[0].number_input(tr("Age"), min_value=1, max_value=120, key="f_age"), sex=c[1].selectbox(tr("Sex"), [0, 1], format_func=lambda x: tr("Female") if x == 0 else tr("Male")),
                 cp=c[2].selectbox(tr("Chest pain type (0-3)"), [0, 1, 2, 3]), trestbps=c[0].number_input(tr("Resting BP (mm Hg)"), min_value=80, max_value=220, key="f_trestbps"),
                 chol=c[1].number_input(tr("Cholesterol (mg/dl)"), min_value=100, max_value=600, key="f_chol"), fbs=c[2].selectbox(tr("Fasting sugar > 120"), [0, 1]),
                 restecg=c[0].selectbox(tr("Resting ECG (0-2)"), [0, 1, 2]), thalach=c[1].number_input(tr("Max heart rate"), min_value=60, max_value=220, key="f_thalach"),
                 exang=c[2].selectbox(tr("Exercise angina"), [0, 1]), oldpeak=c[0].number_input(tr("ST depression"), 0.0, 7.0, 1.0),
                 slope=c[1].selectbox(tr("ST slope (0-2)"), [0, 1, 2]), ca=c[2].selectbox(tr("Major vessels (0-4)"), [0, 1, 2, 3, 4]),
                 thal=c[0].selectbox(tr("Thal (0-3)"), [0, 1, 2, 3]))
        v["bmi"] = c[1].number_input(tr("BMI"), 10.0, 60.0, 24.0); v["smoker"] = c[2].checkbox(tr("Smoker"))
        v["ex"] = c[0].number_input(tr("Exercise days/week"), 0, 7, 3); v["sleep"] = c[1].number_input(tr("Sleep hours"), 3.0, 12.0, 7.0)
        v["family"] = c[2].checkbox(tr("Family history of heart disease")); v["meds"] = st.text_input(tr("Current medications"))
        go = st.form_submit_button(tr("Analyse my risk"))
    if go:
        p = risk(v); q("INSERT INTO rec(u,ts,data,risk) VALUES(?,?,?,?)", (S.u, now(), F.encrypt(json.dumps(v).encode()), p)); log("assessment")
        if p >= .66:
            notify(S.u, f"High heart-risk result ({p*100:.0f}%). Please consult a cardiologist.")
            for (d,) in q("SELECT DISTINCT doc FROM appt WHERE pat=?", (S.u,)): notify(d, f"Patient {S.name}: high-risk result ({p*100:.0f}%).")
        show_result(v, p)

def trends():
    st.header(tr("My records and trends")); R = records(S.u)
    if not R: st.info(tr("No records yet.")); return
    df = pd.DataFrame([{"date": ts, "risk %": r * 100, "chol": d["chol"], "BP": d["trestbps"], "max HR": d["thalach"]} for _, ts, d, r in R]).set_index("date")
    st.line_chart(df); st.dataframe(df)

def monitor():
    st.header(tr("Real-time monitoring and anomaly detection")); df = None
    src = st.radio(tr("Data source"), ["Simulated wearable", "Upload CSV (heart_rate,systolic,diastolic)"], format_func=tr)
    if src.startswith("Sim"):
        ab = st.checkbox(tr("Include an abnormal episode"), True)
        if st.button(tr("Stream 60 minutes of readings")):
            r = np.random.default_rng()
            df = pd.DataFrame({"heart_rate": r.normal(74, 4, 60), "systolic": r.normal(122, 5, 60), "diastolic": r.normal(80, 4, 60)})
            if ab: df.loc[40:43, "heart_rate"] = 138; df.loc[40:43, "systolic"] = 178
    else:
        f = st.file_uploader(tr("CSV"), type="csv", key="w")
        if f: df = pd.read_csv(f)
    if df is not None:
        X = df[["heart_rate", "systolic", "diastolic"]]
        ml = IsolationForest(contamination=0.05, random_state=0).fit(X).predict(X) == -1
        z = ((X - X.mean()) / X.std()).abs().max(axis=1) > 3
        rule = (df.heart_rate > 120) | (df.heart_rate < 45) | (df.systolic >= 180) | (df.systolic < 90) | (df.diastolic >= 110)
        df["alert"] = rule | (ml & z); n = int(df.alert.sum())
        st.line_chart(X)
        if n:
            st.error(f"{n} abnormal readings detected. Patient and linked doctors notified.")
            notify(S.u, f"Monitoring alert: {n} abnormal readings (heart rate/BP).")
            for (d,) in q("SELECT DISTINCT doc FROM appt WHERE pat=?", (S.u,)): notify(d, f"Patient {S.name}: {n} abnormal monitoring readings.")
            st.dataframe(df[df.alert].round(1))
        else: st.success(tr("All readings within normal patterns."))

def reports():
    st.header(tr("Reports")); R = records(S.u)
    if not R: st.info(tr("Run a health check first.")); return
    i = st.selectbox(tr("Record"), range(len(R)), index=len(R) - 1, format_func=lambda k: f"{R[k][1]} - {R[k][3]*100:.0f}%")
    _, ts, d, r = R[i]; show_result(d, r)
    st.download_button(tr("Download PDF report"), pdf_report(S.name, d, r), f"heart_report_{ts[:10]}.pdf", "application/pdf")

def consult():
    st.header(tr("Doctor consultations"))
    docs = {u: n for u, n in q("SELECT u,name FROM users WHERE role='doctor'")}
    if docs:
        with st.form("ap"):
            d = st.selectbox(tr("Cardiologist"), list(docs), format_func=lambda u: docs[u]); c = st.columns(3)
            day = c[0].date_input("Date"); tm = c[1].time_input("Time"); mode = c[2].selectbox(tr("Type"), ["Virtual", "In-person"], format_func=tr)
            sh = st.checkbox(tr("Share my latest AI report with the doctor"), True)
            if st.form_submit_button(tr("Book")):
                q("INSERT INTO appt(pat,doc,whn,mode,shared,status) VALUES(?,?,?,?,?,?)", (S.u, d, f"{day} {tm:%H:%M}", mode, int(sh), "Requested"))
                notify(d, f"New {mode} appointment request from {S.name} for {day} {tm:%H:%M}.", "info"); st.success(tr("Requested"))
    else: st.info(tr("No doctors registered yet. Ask the admin to add one."))
    st.dataframe(pd.DataFrame(q("SELECT whn,doc,mode,status FROM appt WHERE pat=?", (S.u,)), columns=["When", "Doctor", "Type", "Status"]))

def notes():
    st.header(tr("Notifications and reminders"))
    with st.form("rm"):
        m = st.text_input(tr("Reminder (medication, check-up...)")); w = st.text_input(tr("When (e.g. daily 8 AM)"))
        if st.form_submit_button(tr("Add reminder")) and m: notify(S.u, f"Reminder: {m} ({w})", "reminder")
    for ts, msg, k in q("SELECT ts,msg,kind FROM note WHERE u=? ORDER BY id DESC", (S.u,)):
        (st.error if k == "alert" else st.info)(f"{ts} - {msg}")

# ---------- doctor pages ----------
def doc_patients():
    st.header(tr("My patients"))
    pats = [r[0] for r in q("SELECT DISTINCT pat FROM appt WHERE doc=?", (S.u,))]
    if not pats: st.info(tr("No patients have booked with you yet.")); return
    p = st.selectbox(tr("Patient"), pats); R = records(p); log(f"viewed {p}")
    if not R: st.info(tr("No records.")); return
    nm = q("SELECT name FROM users WHERE u=?", (p,), True)[0]; _, ts, d, r = R[-1]
    show_result(d, r); st.line_chart(pd.DataFrame([{"risk %": x[3] * 100} for x in R]))
    st.download_button(tr("Download latest report"), pdf_report(nm, d, r), f"{p}_report.pdf", "application/pdf")
def doc_appts():
    st.header(tr("Appointments"))
    rows = q("SELECT id,pat,whn,mode,shared,status FROM appt WHERE doc=?", (S.u,))
    st.dataframe(pd.DataFrame(rows, columns=["id", "patient", "when", "type", "report shared", "status"]))
    if rows:
        i = st.selectbox(tr("Appointment id"), [r[0] for r in rows]); s = st.radio(tr("Set status"), ["Confirmed", "Completed", "Cancelled"], horizontal=True, format_func=tr)
        if st.button(tr("Update")):
            q("UPDATE appt SET status=? WHERE id=?", (s, i)); notify(q("SELECT pat FROM appt WHERE id=?", (i,), True)[0], f"Your appointment #{i} is {s}.", "info"); st.rerun()

# ---------- analytics, admin ----------
def analytics():
    st.header(tr("Analytics and model quality"))
    c = st.columns(3); c[0].metric(tr("Cross-validated accuracy"), f"{ACC*100:.1f}%"); c[1].metric(tr("Training patients"), len(DF))
    sick = (DF.target == 0) if FLIP else (DF.target == 1); c[2].metric(tr("Disease prevalence"), f"{sick.mean()*100:.0f}%")
    st.subheader(tr("Trends in training data")); DF["band"] = pd.cut(DF.age, [0, 40, 50, 60, 70, 120], labels=["<40", "40s", "50s", "60s", "70+"])
    st.bar_chart(sick.groupby(DF.band, observed=True).mean().rename("disease rate")); st.bar_chart(sick.groupby(DF.sex).mean().rename("disease rate by sex (0=F,1=M)"))
    st.subheader(tr("Lifestyle/vital correlations with disease")); st.bar_chart(DF[COLS].corrwith(sick.astype(int)).sort_values())
    rows = q("SELECT risk FROM rec WHERE id IN (SELECT MAX(id) FROM rec GROUP BY u)")
    if rows:
        st.subheader(tr("Registered patients (latest assessment)")); st.bar_chart(pd.Series([lvl(r[0]) for r in rows]).value_counts())
def admin_users():
    st.header(tr("User management"))
    with st.form("nu"):
        c = st.columns(4); n = c[0].text_input(tr("Name")); u = c[1].text_input(tr("Username")); p = c[2].text_input(tr("Password"), type="password"); r = c[3].selectbox(tr("Role"), ["doctor", "admin", "patient"])
        go_ = st.form_submit_button(tr("Create"))
        if go_ and not (n and u and len(p) >= 8): st.error("Please fill every field and use a password of 8 or more characters.")
        elif go_:
            if q("SELECT 1 FROM users WHERE u=?", (u,)): st.error(tr("Username taken"))
            else: add_user(u, p, r, n); log(f"created {r} {u}"); st.success(tr("Created"))
    st.dataframe(pd.DataFrame(q("SELECT u,name,role FROM users"), columns=["username", "name", "role"]))
    d = st.text_input(tr("Delete username"))
    if st.button(tr("Delete")) and d not in ("admin", ""): q("DELETE FROM users WHERE u=?", (d,)); log(f"deleted {d}"); st.rerun()
    pw = st.text_input(tr("New password for admin"), type="password")
    if st.button(tr("Change admin password")) and len(pw) >= 8:
        s = os.urandom(16).hex(); q("UPDATE users SET pw=?,salt=? WHERE u='admin'", (h(pw, s), s)); st.success(tr("Updated"))
def audit():
    st.header(tr("Audit log")); st.dataframe(pd.DataFrame(q("SELECT * FROM audit ORDER BY ts DESC LIMIT 500"), columns=["time", "user", "action"]))

# ---------- router with role-based access ----------
style()
if "u" not in S: auth(); st.stop()
P = {"patient": {"Health check": health_check, "Records & trends": trends, "Monitoring": monitor, "Reports": reports, "Consultations": consult, "Notifications": notes, "Voice assistant": voice},
     "doctor": {"My patients": doc_patients, "Appointments": doc_appts, "Analytics": analytics, "Notifications": notes},
     "admin": {"Users": admin_users, "Analytics": analytics, "Audit log": audit}}[S.role]
st.sidebar.title("❤️ CardioGuard AI"); st.sidebar.write(f"{S.name} ({S.role})")
prefs(st.sidebar)
if S.get("goto") in P: S.nav = S.pop("goto")
pg = st.sidebar.radio(tr("Menu"), list(P), key="nav", format_func=tr)
if st.sidebar.button(tr("Logout")): log("logout"); S.clear(); st.rerun()
P[pg]()
st.caption(tr("Decision-support tool trained on public data. Not a medical diagnosis; consult a doctor."))
