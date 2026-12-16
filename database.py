from datetime import datetime, timezone
from sqlalchemy import create_engine, Column, Integer, String, DateTime
from sqlalchemy.orm import sessionmaker, declarative_base

DATABASE_URL = "sqlite:///./grid_faults.db"

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class FaultRecord(Base):
    __tablename__= "fault_records"

    id = Column(Integer, primary_key=True, index=True)
    feeder_name = Column(String, index=True)
    voltage_kv = Column(Integer)
    relay_operated = Column(String)
    fault_zone = Column(String)
    status = Column(String, default="Tripped")
    timestamp = Column(DateTime, default=lambda: datetime.now(timezone.utc))

# Creates grid_faults.db and the table automatically
Base.metadata.create_all(bind=engine)
