"""
NODUS Test Sample: user_manager.py
Demonstrates architectural code smells:
1. Large Class / God Class (Excessive responsibilities: Database, Email, SMS, Logging, Caching)
2. High Coupling / Feature Envy (Directly manipulates multiple external domain subsystems)
"""

# class UserManager:
#     def __init__(self, db_conn, email_service, sms_gateway, logger, auth_cache):
#         self.db = db_conn
#         self.email = email_service
#         self.sms = sms_gateway
#         self.logger = logger
#         self.cache = auth_cache

#     def create_user(self, username, email, phone, role):
#         self.logger.info("Creating user: " + username)
#         user_id = self.db.insert("users", {"name": username, "email": email, "phone": phone})
#         self.cache.set("user:" + str(user_id), {"role": role})
#         self.email.send(email, "Welcome to the Platform")
#         self.sms.send(phone, "Your account is ready.")
#         return user_id

#     def delete_user(self, user_id):
#         self.logger.warning("Deleting user: " + str(user_id))
#         self.cache.delete("user:" + str(user_id))
#         self.db.delete("users", user_id)
#         return True

class UserRepository:
    def __init__(self, db_conn):
        self.db = db_conn

    def insert_user(self, username, email, phone):
        return self.db.insert("users", {"name": username, "email": email, "phone": phone})

    def delete_user(self, user_id):
        return self.db.delete("users", user_id)


class NotificationService:
    def __init__(self, email_service, sms_gateway):
        self.email = email_service
        self.sms = sms_gateway

    def send_welcome_email(self, email):
        self.email.send(email, "Welcome to the Platform")

    def send_account_ready_sms(self, phone):
        self.sms.send(phone, "Your account is ready.")


class UserManager:
    def __init__(self, user_repo, notification_service, logger, auth_cache):
        self.user_repo = user_repo
        self.notification_service = notification_service
        self.logger = logger
        self.cache = auth_cache

    def create_user(self, username, email, phone, role):
        self.logger.info(f"Creating user: {username}")
        user_id = self.user_repo.insert_user(username, email, phone)
        self.cache.set(f"user:{user_id}", {"role": role})
        self.notification_service.send_welcome_email(email)
        self.notification_service.send_account_ready_sms(phone)
        return user_id

    def delete_user(self, user_id):
        self.logger.warning(f"Deleting user: {user_id}")
        self.cache.delete(f"user:{user_id}")
        self.user_repo.delete_user(user_id)
        return True 
