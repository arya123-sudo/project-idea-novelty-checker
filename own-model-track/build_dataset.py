"""Expand the own-model dataset: 36 -> 100 ideas, 60 -> 150 pairs.
Sources are labelled honestly: seed rows are the existing sample projects,
new ideas are team-brainstormed, paraphrase pairs are team-written rewordings.
"""
import csv, json, pathlib

HERE = pathlib.Path(__file__).parent
DATA = HERE / "dataset"
SRC = HERE.parent / "novelty-checker" / "data"

# ---------------- 64 NEW IDEAS (team-brainstormed) ----------------
# title, abstract, domain, tech_stack, year
NEW_IDEAS = [
 ("Rainfall Prediction for Karnataka Districts", "Regression and time-series models forecast district-level rainfall from historical weather records to support farming and water planning.", "Weather & Climate", "Python, scikit-learn, Pandas", 2025),
 ("Handwritten Digit Recognition System", "A neural network recognises handwritten digits from scanned images so paper forms can be digitised automatically.", "Computer Vision", "Python, TensorFlow, OpenCV", 2023),
 ("Chatbot for Mental Health First Aid", "A supportive conversational assistant that screens for stress and anxiety symptoms and suggests coping steps and professional help when risk is high.", "Healthcare", "Python, NLP, Flask", 2025),
 ("Vehicle Number Plate Recognition", "Camera images of vehicles are processed to extract number plate text automatically for parking and toll systems.", "Computer Vision", "Python, OpenCV, OCR", 2024),
 ("Crop Price Prediction for Farmers", "Machine learning models forecast market prices of crops from mandi data so farmers can choose when and where to sell.", "Agriculture", "Python, XGBoost, Pandas", 2025),
 ("Automatic Essay Grading System", "NLP models score student essays on grammar, coherence and content relevance to assist teachers with first-pass evaluation.", "Education", "Python, NLP, Transformers", 2024),
 ("Smart Energy Meter Dashboard", "Household electricity consumption is collected from smart meters and visualised with alerts for abnormal usage.", "IoT & Energy", "IoT, React, Firebase", 2024),
 ("Movie Recommendation Engine", "A recommender suggests films from user ratings and viewing history using collaborative filtering.", "Entertainment", "Python, Surprise, Flask", 2023),
 ("Heart Disease Risk Prediction", "Classification models estimate heart disease risk from clinical parameters such as cholesterol, blood pressure and ECG results.", "Healthcare", "Python, scikit-learn", 2024),
 ("Automatic Attendance via RFID Cards", "Students tap RFID cards at the classroom door and attendance is recorded to a server without manual entry.", "Education", "Arduino, RFID, MySQL", 2023),
 ("Road Accident Severity Prediction", "Models predict the severity of road accidents from location, time, weather and vehicle data to help emergency planning.", "Public Safety", "Python, Random Forest", 2025),
 ("Speech Emotion Recognition", "Audio features from speech recordings are classified into emotions such as happy, sad, angry and neutral.", "Speech & Audio", "Python, Librosa, CNN", 2024),
 ("Online Bus Ticket Booking System", "Passengers search routes, view seat availability and book bus tickets with digital payment.", "Transport", "HTML, CSS, JavaScript, MySQL", 2023),
 ("Plant Watering Reminder App", "A mobile app tracks plant species and soil dryness schedules and reminds owners when to water their plants.", "Agriculture", "Flutter, Firebase", 2024),
 ("Fake Product Review Detection", "Text classifiers identify fabricated e-commerce reviews using linguistic patterns and reviewer behaviour.", "E-Commerce", "Python, NLP, scikit-learn", 2025),
 ("Garbage Classification with Computer Vision", "A camera system sorts waste images into plastic, metal, organic and paper categories for recycling units.", "Environment", "Python, CNN, Raspberry Pi", 2025),
 ("Student Performance Prediction", "Models forecast a student's end-semester result from attendance, internal marks and assignment scores so mentors can intervene early.", "Education", "Python, scikit-learn", 2024),
 ("Sign Language Alphabet Tutor", "An interactive tutor teaches sign language alphabets and quizzes learners using webcam hand tracking.", "Accessibility", "Python, MediaPipe", 2025),
 ("Cyberbullying Detection on Social Media", "NLP classifiers flag abusive and harassing comments on social platforms for moderation.", "Social Media Safety", "Python, BERT, NLP", 2025),
 ("Smart Parking Finder App", "Drivers see live availability of parking spaces near a destination collected from lot operators and sensors.", "Transport", "Flutter, Google Maps API", 2024),
 ("Blood Donor Matching Platform", "A platform matches blood requests from hospitals with nearby eligible donors by blood group and location.", "Healthcare", "React, Node.js, MongoDB", 2024),
 ("Weather-Based Crop Advisory", "Farmers receive crop care advisories generated from short-term weather forecasts and crop stage data.", "Agriculture", "Python, Weather API, SMS", 2025),
 ("Automatic Question Answering for E-Learning", "Students ask questions about course material and an NLP system answers from lecture notes and textbooks.", "Education", "Python, RAG, LLM APIs", 2025),
 ("Elderly Fall Detection Wearable", "A wearable device with accelerometer sensors detects falls of elderly users and alerts family members with location.", "Healthcare IoT", "ESP32, Flutter", 2025),
 ("Traffic Congestion Prediction", "Time-series models predict traffic congestion levels on city roads from historical flow and event data.", "Transport", "Python, LSTM", 2024),
 ("Digital Notice Board with Mobile Updates", "College notices are published from a mobile app to digital display boards across campus in real time.", "Campus Systems", "Android, Firebase, Raspberry Pi", 2023),
 ("Resume Builder with ATS Score", "Users build resumes in templates and get an ATS compatibility score with keyword suggestions for a target job.", "Careers", "React, NLP", 2025),
 ("Water Leakage Detection in Pipelines", "Pressure and flow sensor data is analysed to detect and locate leaks in municipal water pipelines.", "IoT & Utilities", "IoT, Python, ML", 2025),
 ("Online Auction Platform", "Users list items for auction and bid in real time with automatic winner selection and payment records.", "E-Commerce", "MERN Stack", 2024),
 ("Forest Fire Detection from Satellite Images", "Deep learning models scan satellite imagery to detect early forest fire hotspots and alert forest departments.", "Environment", "Python, CNN, Satellite Data", 2025),
 ("Personalised Diet Recommendation", "A system recommends daily meal plans from a user's health goals, allergies and regional food preferences.", "Healthcare", "Python, Recommendation Systems", 2024),
 ("Exam Hall Seating Arrangement System", "Software automatically allots exam halls and seats to students from multiple departments without clashes.", "Education", "Java, MySQL", 2023),
 ("Voice-Based Email for Visually Impaired", "Visually impaired users compose, read and manage emails entirely through voice commands and speech output.", "Accessibility", "Python, Speech Recognition", 2024),
 ("Stock Market News Sentiment Dashboard", "Financial news headlines are scored for sentiment and shown alongside stock movements for retail investors.", "Finance", "Python, NLP, Streamlit", 2025),
 ("Smart Attendance using QR Codes", "Students scan a rotating QR code displayed in class to mark attendance, preventing proxy marking.", "Education", "Flutter, Firebase", 2024),
 ("Disease Outbreak Early Warning System", "Public health data and search trends are analysed to warn of possible disease outbreaks in a region.", "Healthcare", "Python, Time Series", 2025),
 ("Automatic Meter Reading from Photos", "Utility staff photograph analogue meters and OCR extracts the reading, removing manual typing errors.", "Utilities", "Python, OCR, CNN", 2024),
 ("Lost and Found Portal for Campus", "Students post lost or found items on campus with photos and get matched suggestions automatically.", "Campus Systems", "React, Firebase", 2023),
 ("Kannada Voice Assistant for Farmers", "Farmers speak in Kannada to ask about weather, crop prices and schemes, and hear spoken answers.", "Agriculture", "Python, Kannada ASR, TTS", 2025),
 ("Online Food Ordering with Diet Filters", "A food ordering platform filters dishes by calories, allergens and diet type such as vegan or diabetic-friendly.", "Food Tech", "MERN Stack", 2024),
 ("Plagiarism Checker for Assignments", "Student submissions are compared against a corpus of documents using text similarity to estimate originality.", "Education", "Python, TF-IDF, NLP", 2023),
 ("Smart Helmet for Miners", "A helmet with gas, temperature and impact sensors alerts control rooms about dangerous conditions underground.", "Industrial Safety", "IoT, ESP32", 2025),
 ("Bus Arrival Time Prediction", "GPS traces of buses are used to predict arrival times at stops more accurately than static schedules.", "Transport", "Python, GPS Data, ML", 2025),
 ("AI-Based Mock Interview Platform", "Students practise interviews with an AI interviewer that asks questions and scores answers with feedback.", "Careers", "Python, LLM APIs, React", 2025),
 ("Soil Nutrient Analysis from Images", "Soil sample photos are analysed to estimate nutrient levels and recommend fertiliser doses.", "Agriculture", "Python, CNN", 2024),
 ("Emergency Vehicle Priority at Signals", "Traffic signals detect approaching ambulances through GPS beacons and switch to green to clear their path.", "Public Safety", "IoT, GPS, Arduino", 2025),
 ("Digital Library Seat Reservation", "Students reserve library seats for time slots and check live seat availability from an app.", "Campus Systems", "Flutter, Firebase", 2024),
 ("Customer Churn Prediction for Telecom", "Models identify telecom subscribers likely to cancel so retention teams can offer targeted plans.", "Business Analytics", "Python, XGBoost", 2024),
 ("Automatic Subtitle Generation for Videos", "Speech in videos is transcribed and timed subtitles are generated automatically in multiple languages.", "Media Tech", "Python, Whisper, NLP", 2025),
 ("Hostel Room Allocation System", "Hostel rooms are allotted to students based on preferences, seniority and availability rules.", "Campus Systems", "PHP, MySQL", 2023),
 ("Medicine Reminder and Tracker App", "Patients get reminders for medicine doses and family members can track adherence from a shared dashboard.", "Healthcare", "Flutter, Firebase", 2024),
 ("Road Sign Language Translation for Tourists", "A phone camera translates road sign boards from regional languages into the tourist's language in real time.", "Travel Tech", "Python, OCR, Translation API", 2025),
 ("Electric Vehicle Charging Station Finder", "EV owners locate nearby charging stations with live slot availability and route planning.", "Transport", "React Native, Maps API", 2025),
 ("Online Grievance Redressal System", "Citizens file complaints about civic issues and track resolution status with department-wise routing.", "Governance", "MERN Stack", 2024),
 ("Face Mask Detection in Public Places", "Cameras check whether people in public areas are wearing masks and count violations for facility managers.", "Public Safety", "Python, YOLO", 2023),
 ("Smart Study Planner", "An app builds a personalised study timetable from syllabus weightage, exam dates and the student's free hours.", "Education", "Flutter, Python", 2025),
 ("Crop Insurance Claim Verification", "Satellite and weather data are used to verify crop damage claims and speed up insurance processing.", "Agriculture", "Python, Satellite Data, ML", 2025),
 ("AI Proctored Coding Assessment Platform", "Coding tests are conducted online with browser lockdown, webcam checks and automatic code scoring.", "Education", "React, Python, Docker", 2025),
 ("Pet Adoption Matching Platform", "Shelters list pets and adopters are matched by lifestyle, home type and pet temperament.", "Social Good", "React, Node.js", 2024),
 ("Noise Pollution Monitoring Network", "Microphone sensors across a city record noise levels and generate pollution heat maps for authorities.", "Environment", "IoT, Python", 2024),
 ("Automatic Bill Splitting App", "Groups photograph a restaurant bill and the app splits items and taxes per person with UPI payment links.", "Finance", "Flutter, OCR", 2024),
 ("Mental Health Journaling with Mood Trends", "Users journal daily and the app charts mood trends from their writing using sentiment analysis.", "Healthcare", "Flutter, NLP", 2025),
 ("Smart Classroom Energy Saver", "Occupancy sensors switch off lights and fans in empty classrooms to save electricity.", "IoT & Energy", "Arduino, PIR Sensors", 2023),
 ("Farmer-to-Buyer Direct Marketplace", "Farmers list produce and sell directly to buyers, removing middlemen and showing live mandi prices.", "Agriculture", "MERN Stack", 2025),
]

# ------------- PARAPHRASES of the 36 seed ideas (label 1) -------------
PARAPHRASES = [
 "Class attendance is taken automatically when a camera recognises each student's face and logs their presence, so no manual roll call is needed.",
 "A deep learning image model examines photos of crop leaves and identifies which disease the plant is suffering from, guiding farmers to treat it early.",
 "A conversational program answers common questions from students and parents about joining the college, its fees and its facilities.",
 "Hand movements captured on camera are interpreted by a neural network and converted into written words and spoken output for people who use sign language.",
 "An automated system reads news stories and decides whether each one is genuine reporting or fabricated misinformation.",
 "A vision model recognises traffic signs in road images so that driver-assistance and self-driving systems can react to them.",
 "Social media posts are analysed to judge whether public feeling about a topic is favourable, unfavourable or neutral.",
 "Field sensors track how wet the soil is, and a predictive model decides the right time to water crops, saving water.",
 "Banking transactions are screened by algorithms that spot card payments which look like fraud.",
 "Lights and appliances at home respond to spoken instructions through a microphone and connected switches.",
 "Leaf photographs are sorted by a convolutional network into healthy plants and plants showing signs of disease.",
 "Recruiters' software reads CVs and ranks applicants by how well their profiles match a job opening.",
 "A dashboard camera watches the person driving and sounds a warning if their eyes close or they start yawning from sleepiness.",
 "A recurrent neural network trained on past share prices tries to forecast where a stock will move next.",
 "Security camera footage is analysed in real time to locate people, vehicles and unusual objects in the scene.",
 "From a patient's measurements like blood sugar, body mass index and age, a model estimates their likelihood of developing diabetes.",
 "During remote exams, software watches students through their webcam and flags behaviour that could be cheating.",
 "Songs are suggested to listeners based on what people with similar tastes have enjoyed and on the audio properties of tracks.",
 "Pollution and weather readings from stations across the city feed a model that estimates the air quality index in advance.",
 "A website helps homes book collection of old electronic items by verified recyclers and follow the disposal process.",
 "MRI scans of the brain are examined by a deep learning system that highlights regions where a tumour may be present.",
 "Cameras over a car park work out which bays are free and show drivers the open spaces as they arrive.",
 "Websites are examined for warning signs in their addresses and content so users can be warned about phishing scams.",
 "A library assistant suggests books to readers based on their subjects, interests and what they borrowed earlier.",
 "Degrees and certificates are anchored to a blockchain as hashes, letting anyone confirm a certificate is genuine and untampered.",
 "Traffic cameras spot motorbike riders travelling without a helmet and capture their vehicle plates for the authorities.",
 "Soil conditions, rainfall and satellite observations are combined to estimate how much crop a field will produce.",
 "Sensors placed in lakes and tanks continuously check water properties like acidity and cloudiness and report problems on a dashboard.",
 "People upload a PDF and ask questions about it; the system finds the relevant passages and answers in plain language using a large language model.",
 "Patterns in household electricity meter readings are studied to catch people stealing power or tampering with meters.",
 "Phones carried by road users record bumps and locations, building a map of potholes for the city to repair.",
 "Public waste bins report how full they are using distance sensors, so collection trucks visit only the bins that need emptying.",
 "Patients reserve doctor visits online and watch their token number move in a live queue instead of crowding the waiting hall.",
 "Cameras on farms recognise wild animals entering fields at night and raise an alarm so crops can be protected.",
 "Balanced exam papers are assembled automatically from a question bank according to syllabus coverage and thinking-skill levels.",
 "An app reads a person's spending messages, groups expenses into categories and estimates what they will spend next month.",
]

# paraphrases for first 9 NEW ideas (label 1)
NEW_PARAPHRASES = [
 "Historical weather records are used to estimate how much rain different districts of Karnataka will receive in coming weeks.",
 "Numbers written by hand on paper are read by a neural network so forms can be converted into digital data without typing.",
 "A caring chat assistant talks with people about stress and low mood, offers first-aid coping advice and points them to professionals when needed.",
 "Vehicle plates are photographed and their registration text is extracted automatically for use at parking gates and tolls.",
 "Past market rates are analysed to estimate future prices of agricultural produce, helping growers decide the best time to sell.",
 "Software marks student essays automatically, judging writing quality and relevance so teachers can review results faster.",
 "A dashboard shows how much electricity a home is using from its smart meter and warns when consumption looks unusual.",
 "Films are recommended to a viewer from the ratings and habits of other viewers with similar taste.",
 "Clinical details such as blood pressure, cholesterol and ECG readings are used to estimate a person's chance of heart disease.",
]

# ------------- label-0 pairs: (index into all 100 ideas, index) -------------
# hand-picked clearly-different topic pairs (seed idx 0-35, new idx 36-99)
ZERO_PAIRS = [
 (0,13),(1,8),(2,26),(3,32),(4,55),(5,45),(6,74),(7,85),(9,28),(10,70),
 (11,36),(12,50),(14,95),(15,62),(16,81),(17,90),(18,44),(19,68),(20,58),(21,88),
 (22,40),(23,77),(24,93),(25,52),(27,66),(29,83),(30,99),(31,48),(33,60),(34,72),
 (35,42),(36,80),(37,97),(38,57),(39,91),(41,64),(43,86),(46,69),(47,98),(49,75),
 (51,84),(53,92),(54,63),(56,79),(59,94),
]

def main():
    seeds = json.loads((SRC / "dept_projects.json").read_text())
    ideas = []  # (title, abstract, domain, tech, year, source)
    for p in seeds:
        ideas.append((p["title"], p["abstract"], "", "", p.get("year", ""), "sample_seed_replace_with_collected"))
    for t, a, d, s, y in NEW_IDEAS:
        ideas.append((t, a, d, s, y, "team_brainstormed"))
    assert len(ideas) == 100, len(ideas)

    with open(DATA / "ideas_dataset.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["idea_id","title","abstract","domain","tech_stack","year","source"])
        for i, (t, a, d, s, y, src) in enumerate(ideas, 1):
            w.writerow([f"IDEA-{i:03d}", t, a, d, s, y, src])

    def text(i):
        t, a = ideas[i][0], ideas[i][1]
        return f"{t}. {a}"

    pairs = list(csv.DictReader(open(SRC / "labeled_pairs.csv")))
    out = []
    for r in pairs:
        lab = int(r["label"])
        out.append((r["idea_a"], r["idea_b"], lab, "duplicate_or_similar" if lab == 1 else "different"))
    for i, para in enumerate(PARAPHRASES):
        out.append((text(i), para, 1, "duplicate_or_similar"))
    for j, para in enumerate(NEW_PARAPHRASES):
        out.append((text(36 + j), para, 1, "duplicate_or_similar"))
    for a, b in ZERO_PAIRS:
        out.append((text(a), text(b), 0, "different"))

    with open(DATA / "pairs_dataset.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["pair_id","idea_a","idea_b","label","relation"])
        for i, (a, b, lab, rel) in enumerate(out, 1):
            w.writerow([f"PAIR-{i:03d}", a, b, lab, rel])
    pos = sum(1 for p in out if p[2] == 1)
    print(f"ideas: {len(ideas)}  pairs: {len(out)}  label1: {pos}  label0: {len(out)-pos}")

if __name__ == "__main__":
    main()
