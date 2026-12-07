PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS predictions (
    request_id TEXT PRIMARY KEY,
    timestamp TEXT NOT NULL,

    LIMIT_BAL REAL NOT NULL,
    AGE INTEGER NOT NULL,
    EDUCATION INTEGER NOT NULL,

    PAY_1 INTEGER NOT NULL,
    PAY_2 INTEGER NOT NULL,
    PAY_3 INTEGER NOT NULL,
    PAY_4 INTEGER NOT NULL,
    PAY_5 INTEGER NOT NULL,
    PAY_6 INTEGER NOT NULL,

    BILL_AMT1 REAL NOT NULL,
    BILL_AMT2 REAL NOT NULL,
    BILL_AMT3 REAL NOT NULL,
    BILL_AMT4 REAL NOT NULL,
    BILL_AMT5 REAL NOT NULL,
    BILL_AMT6 REAL NOT NULL,

    PAY_AMT1 REAL NOT NULL,
    PAY_AMT2 REAL NOT NULL,
    PAY_AMT3 REAL NOT NULL,
    PAY_AMT4 REAL NOT NULL,
    PAY_AMT5 REAL NOT NULL,
    PAY_AMT6 REAL NOT NULL,

    default_probability REAL NOT NULL
        CHECK (default_probability BETWEEN 0 AND 1),

    decision TEXT NOT NULL
        CHECK (decision IN ('accept', 'review', 'reject')),

    model_version TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS feedback (
    request_id TEXT PRIMARY KEY
        REFERENCES predictions(request_id),

    true_label INTEGER NOT NULL
        CHECK (true_label IN (0, 1)),

    timestamp TEXT NOT NULL
);
