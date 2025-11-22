import pandas as pd
import numpy as np
from faker import Faker
import random

fake = Faker()
np.random.seed(42)
random.seed(42)

def generate_synthetic_data(num_samples=5000):
    data = []
    
    for _ in range(num_samples):
        # Demographics
        gender = random.choice(['Male', 'Female', 'Other'])
        ethnicity = random.choice(['Group A', 'Group B', 'Group C', 'Group D', 'Group E'])
        socioeconomic_status = random.choice(['Low', 'Middle', 'High'])
        first_generation = random.choice([0, 1]) # 1 for Yes
        
        # Academics
        # Correlate GPA and SAT slightly
        base_intelligence = np.random.normal(0.5, 0.15)
        base_intelligence = np.clip(base_intelligence, 0, 1)
        
        gpa = 2.0 + (base_intelligence * 2.0) + np.random.normal(0, 0.1)
        gpa = np.clip(gpa, 0.0, 4.0)
        
        sat = 800 + (base_intelligence * 800) + np.random.normal(0, 50)
        sat = int(np.clip(sat, 400, 1600))
        
        act = int(sat / 1600 * 36) + np.random.randint(-2, 3)
        act = int(np.clip(act, 1, 36))
        
        ap_courses = int(base_intelligence * 10) + np.random.randint(0, 5)
        ap_courses = max(0, ap_courses)
        
        # Extracurriculars
        leadership_roles = np.random.poisson(1)
        volunteering_hours = int(np.random.exponential(50))
        club_memberships = np.random.randint(0, 5)
        sports_participation = random.choice([0, 1])
        
        # Essays & Recommendations
        essay_length = int(np.random.normal(650, 100)) # Common App limit approx
        essay_sentiment = np.random.uniform(0, 1) # 0 to 1
        recommendation_strength = np.random.uniform(1, 10) # 1 to 10
        num_recommendations = np.random.randint(1, 4)
        
        # Target Calculation (Admission Probability)
        # Weighted sum of features
        score = (
            (gpa / 4.0) * 0.35 +
            (sat / 1600) * 0.25 +
            (recommendation_strength / 10) * 0.15 +
            (essay_sentiment) * 0.10 +
            (ap_courses / 15) * 0.05 +
            (leadership_roles * 0.02) +
            (volunteering_hours / 500 * 0.03)
        )
        
        # Adjust for SES and First Gen (Affirmative action simulation / Contextual factors)
        if socioeconomic_status == 'Low':
            score += 0.05
        if first_generation == 1:
            score += 0.03
            
        # Add noise
        score += np.random.normal(0, 0.05)
        score = np.clip(score, 0, 1)
        
        admitted = 1 if score > 0.75 else 0 # Threshold for elite university
        
        data.append({
            'Gender': gender,
            'Ethnicity': ethnicity,
            'SocioeconomicStatus': socioeconomic_status,
            'FirstGeneration': first_generation,
            'GPA': round(gpa, 2),
            'SAT': sat,
            'ACT': act,
            'AP_Courses': ap_courses,
            'LeadershipRoles': leadership_roles,
            'VolunteeringHours': volunteering_hours,
            'ClubMemberships': club_memberships,
            'SportsParticipation': sports_participation,
            'EssayLength': essay_length,
            'EssaySentiment': round(essay_sentiment, 2),
            'RecommendationStrength': round(recommendation_strength, 1),
            'NumRecommendations': num_recommendations,
            'AdmissionProbability': round(score, 4),
            'Admitted': admitted
        })
        
    return pd.DataFrame(data)

if __name__ == "__main__":
    df = generate_synthetic_data(5000)
    output_path = "d:/xtreme/data/university_admission_data.csv"
    df.to_csv(output_path, index=False)
    print(f"Data generated and saved to {output_path}")
    print(df.head())
