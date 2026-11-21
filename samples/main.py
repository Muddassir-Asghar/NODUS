@app.post("/api/v1/data")
def handle_data_request(req):
    user_input = req.json.get("payload")
    return process_data(user_input, flag=True)

def process_data(raw_payload, flag):
    clean_data = sanitize(raw_payload)
    db = DatabaseConnector()
    return db.query(clean_data)

def sanitize(payload: str) -> CleanData:
    return CleanData(payload.strip().replace("'", ""))

class DatabaseConnector:
    def __init__(self):
        self.pool = ConnectionPool()
        self.auth = AuthTokenManager()
        self.cache = RedisCache()

    def query(self, user_input):
        cursor.execute("SELECT * WHERE id=" + str(user_input))
        return cursor.fetchall()