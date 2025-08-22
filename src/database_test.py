# src/database_test.py
import psycopg
from sqlalchemy import create_engine, text
import os


class DatabaseTester:
    def __init__(self):
        # Database connection string
        self.db_url =  f"postgresql+psycopg://{os.getenv('USER')}@localhost/viral_clipper_dev"

    def test_psycopg_connection(self):
        """Test raw PostgreSQL connection"""
        try:
            with psycopg.connect(
                host="localhost",
                dbname="viral_clipper_dev",
                user=os.getenv("USER"),  # Your macOS username
            ) as conn:
                with conn.cursor() as cursor:
                    cursor.execute("SELECT version();")
                    version = cursor.fetchone()
                    print(f"✅ PostgreSQL Connection Success!")
                    print(f"Database Version: {version[0]}")
                return True
        except Exception as e:
            print(f"❌ Connection failed: {e}")
            return False

    def test_sqlalchemy_connection(self):
        """Test SQLAlchemy ORM connection"""
        try:
            engine = create_engine(self.db_url)
            with engine.connect() as conn:
                result = conn.execute(text("SELECT 'SQLAlchemy works!' as message"))
                message = result.fetchone()[0]
                print(f"✅ SQLAlchemy Connection Success!")
                print(f"Message: {message}")
            return True
        except Exception as e:
            print(f"❌ SQLAlchemy connection failed: {e}")
            return False

if __name__ == "__main__":
    tester = DatabaseTester()
    print("🔌 Testing Database Connections...\n")
    tester.test_psycopg_connection()
    print()
    tester.test_sqlalchemy_connection()