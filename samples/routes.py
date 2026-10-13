"""
Nodus Demo: api/routes.py
Demonstrates architectural smell:
- Feature Envy & Tight Coupling: Route handler directly manipulates database entities
"""

from fastapi import APIRouter, HTTPException

router = APIRouter()

@router.get("/api/v1/users/{user_id}")
def get_user_profile(user_id: int):
    # Tight coupling with raw connection without service abstraction
    db = DatabaseConnector()
    user = db.query(f"SELECT * FROM users WHERE id={user_id}")
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    return {"status": "success", "data": user}
