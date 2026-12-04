"""Background processing (Day 10): the Celery application, and later its tasks.

Celery and Redis are imported ONLY under this package. Redis is the message broker and nothing
else: there is no Celery result backend, and every job's state lives in PostgreSQL.
"""
