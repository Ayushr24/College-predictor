import requests

data = {
    "Gender": "Male",
    "Ethnicity": "Group A",
    "SocioeconomicStatus": "High",
    "FirstGeneration": 0,
    "GPA": 3.9,
    "SAT": 1550,
    "ACT": 34,
    "AP_Courses": 8,
    "LeadershipRoles": 3,
    "VolunteeringHours": 200,
    "ClubMemberships": 4,
    "SportsParticipation": 1,
    "EssayLength": 600,
    "EssaySentiment": 0.9,
    "RecommendationStrength": 9.0,
    "NumRecommendations": 3
}

try:
    response = requests.post("http://localhost:8000/predict", json=data)
    print(response.status_code)
    print(response.json())
except Exception as e:
    print(e)
