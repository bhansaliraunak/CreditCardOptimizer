# Test Suite for Credit Card Optimization Engine

This directory contains comprehensive tests for all phases of the system.

## Test Structure

```
tests/
├── test_optimization_engine.py    # Phase 6: Optimization tests
├── test_orchestrator.py           # Phase 7: Orchestrator tests
├── test_conversation.py           # Phase 8: Conversation tests
├── test_response_formatter.py     # Phase 9: Response layer tests
├── test_scheduler.py              # Phase 10: Scheduled ingestion tests
└── integration/                   # Integration tests
    └── test_full_pipeline.py      # End-to-end tests
```

## Running Tests

### Install Test Dependencies

```bash
pip install pytest pytest-asyncio pytest-cov
```

### Run All Tests

```bash
pytest tests/
```

### Run Specific Test File

```bash
pytest tests/test_optimization_engine.py
```

### Run with Coverage

```bash
pytest --cov=src/credit_optimizer tests/
```

### Run Specific Test Class

```bash
pytest tests/test_optimization_engine.py::TestUtilityComputation
```

### Run Specific Test

```bash
pytest tests/test_optimization_engine.py::TestUtilityComputation::test_optimize_returns_recommendations
```

## Test Categories

### Unit Tests

Test individual components in isolation:
- Optimization engine utility computation
- Weight personalization
- Point valuation
- Constraint checking
- Response formatting
- Update detection

### Integration Tests

Test component interactions:
- Full reasoning pipeline (retrieval → extraction → optimization → response)
- Conversation flow with profile building
- Scheduled ingestion with update detection

### Canonical Test Scenarios

8 canonical scenarios from architecture (in `integration/test_full_pipeline.py`):
1. Traveler with high-value transaction
2. Cashback optimizer with everyday spend
3. Debt stressed with large purchase
4. Milestone hunter near threshold
5. Balanced user with merchant offer
6. High utilization warning
7. No eligible cards
8. Multiple cards equal utility

## Test Fixtures

Common fixtures are defined in each test file:
- `optimization_engine`: OptimizationEngine instance
- `sample_transaction`: TransactionContext
- `traveler_profile`: UserProfile with Traveler persona
- `sample_card_facts`: ExtractedCardFacts with test data

## Mocking

Tests use mocks for:
- LLM calls (intent extraction, fact extraction)
- External API calls (web fetching, PDF fetching)
- Database operations (registry store)

## Assertions

Tests verify:
- Correct data structures returned
- Mathematical correctness of utility computation
- Proper weight application
- Constraint enforcement
- Response formatting quality
- Citation accuracy

## Performance Tests

Performance benchmarks (optional):
- Optimization latency <10ms per card
- Retrieval latency <100ms
- End-to-end query processing <2s

## Continuous Integration

Tests are designed to run in CI/CD pipelines:
- No external dependencies required
- All data mocked or fixtures
- Fast execution (<30s for full suite)

---

*Made with Bob*