import { useState } from 'react'
import axios from 'axios'
import './App.css'

function App() {
  const [formData, setFormData] = useState({
    Gender: 'Female',
    Ethnicity: 'Group A',
    SocioeconomicStatus: 'Middle',
    FirstGeneration: 0,
    GPA: 3.8,
    SAT: 1450,
    ACT: 32,
    AP_Courses: 5,
    LeadershipRoles: 2,
    VolunteeringHours: 100,
    ClubMemberships: 3,
    SportsParticipation: 0,
    EssayLength: 650,
    EssaySentiment: 0.8,
    RecommendationStrength: 8.5,
    NumRecommendations: 2
  })
  
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)

  const handleChange = (e) => {
    const { name, value } = e.target
    setFormData(prev => ({
      ...prev,
      [name]: ['Gender', 'Ethnicity', 'SocioeconomicStatus'].includes(name) ? value : Number(value)
    }))
  }

  const handleSubmit = async (e) => {
    e.preventDefault()
    setLoading(true)
    setError(null)
    setResult(null)
    
    try {
      const response = await axios.post('http://localhost:8000/predict', formData)
      setResult(response.data)
    } catch (err) {
      setError('Error fetching prediction. Ensure API is running.')
      console.error(err)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="container">
      <h1>University Admission Predictor</h1>
      <div className="card">
        <form onSubmit={handleSubmit}>
          <div className="grid">
            <label>
              GPA (0-4.0):
              <input type="number" step="0.01" name="GPA" value={formData.GPA} onChange={handleChange} />
            </label>
            <label>
              SAT (400-1600):
              <input type="number" name="SAT" value={formData.SAT} onChange={handleChange} />
            </label>
            <label>
              ACT (1-36):
              <input type="number" name="ACT" value={formData.ACT} onChange={handleChange} />
            </label>
            <label>
              AP Courses:
              <input type="number" name="AP_Courses" value={formData.AP_Courses} onChange={handleChange} />
            </label>
            <label>
              Leadership Roles:
              <input type="number" name="LeadershipRoles" value={formData.LeadershipRoles} onChange={handleChange} />
            </label>
            <label>
              Volunteering Hours:
              <input type="number" name="VolunteeringHours" value={formData.VolunteeringHours} onChange={handleChange} />
            </label>
             <label>
              Club Memberships:
              <input type="number" name="ClubMemberships" value={formData.ClubMemberships} onChange={handleChange} />
            </label>
            <label>
              Essay Sentiment (0-1):
              <input type="number" step="0.1" name="EssaySentiment" value={formData.EssaySentiment} onChange={handleChange} />
            </label>
             <label>
              Rec Strength (1-10):
              <input type="number" step="0.1" name="RecommendationStrength" value={formData.RecommendationStrength} onChange={handleChange} />
            </label>
          </div>
          
          <button type="submit" disabled={loading}>
            {loading ? 'Calculating...' : 'Predict Chance'}
          </button>
        </form>
        
        {error && <p className="error">{error}</p>}
        
        {result && (
          <div className="result">
            <h2>Probability: {(result.admission_probability * 100).toFixed(2)}%</h2>
            <h3 className={result.prediction === 'Admitted' ? 'success' : 'fail'}>
              Prediction: {result.prediction}
            </h3>
          </div>
        )}
      </div>
    </div>
  )
}

export default App
