# Part F: API Performance and Reliability Assessment

## 1. Objective

This document evaluates the performance and basic input-validation behaviour of the Swiggy Care Copilot FastAPI application.

Three endpoints were tested:

- `POST /predict-risk`
- `POST /triage`
- `POST /ask`

The assessment uses the nine valid requests and three invalid requests documented in the API testing log.

## 2. API Response-Time Analysis

### 2.1 Observed Response Times

| Endpoint | Valid request response times (ms) | Average (ms) |
|---|---|---:|
| `/predict-risk` | 326.446, 54.628, 48.450 | 143.175 |
| `/triage` | 1346.754, 34.453, 50.962 | 477.390 |
| `/ask` | 67.642, 70.715, 139.202 | 92.520 |

The average response times were calculated using the three valid requests recorded for each endpoint.

### 2.2 Performance Interpretation

**Refund-risk prediction**

The `/predict-risk` endpoint recorded an average response time of approximately 143.175 ms.

The first request took longer than the subsequent two requests.

**Ticket classification**

The `/triage` endpoint recorded an average response time of approximately 477.390 ms.

Its first request took 1346.754 ms, while the next two requests were substantially faster.

**Policy answering**

The `/ask` endpoint recorded an average response time of approximately 92.520 ms.

All three valid requests completed successfully, with response times ranging from 67.642 ms to 139.202 ms.

The recorded measurements show variation between requests. Additional repeated testing would be necessary to establish stable performance characteristics.

## 3. Input Validation Assessment

Each endpoint was tested with one invalid request.

| Endpoint | Invalid input | HTTP status | Validation result |
|---|---|---:|---|
| `/predict-risk` | `items_count = 0` | 422 | Rejected |
| `/triage` | Ticket text shorter than 3 characters | 422 | Rejected |
| `/ask` | Empty message | 422 | Rejected |

All three invalid requests returned HTTP 422 responses.

This demonstrates that the application validates these input constraints before processing the requests.

## 4. Functional Reliability

All nine valid API requests returned HTTP 200.

The endpoints successfully demonstrated:

- Refund probability prediction and high-risk classification.
- Customer complaint categorisation.
- Policy-based answers with policy IDs.
- Trace information for policy-answering requests.

The responses also contained the expected output fields for their respective endpoints.

## 5. Performance and Reliability Risks

### 5.1 Variable Response Time

The first request to the refund-risk and ticket-classification endpoints took longer than their subsequent requests.

This variation should be investigated through repeated tests before establishing production latency expectations.

### 5.2 Limited Test Coverage

The current API testing log contains only three valid requests and one invalid request per endpoint.

This is sufficient for basic functional verification but not for comprehensive performance or reliability testing.

### 5.3 Input Validation Coverage

The tests verify selected invalid input conditions, but they do not cover every possible invalid value or malformed request.

### 5.4 Concurrent Request Handling

The recorded tests do not establish how the application performs when multiple clients send requests simultaneously.

Load and concurrency testing would be necessary before production deployment.

### 5.5 Dependency Availability

The API depends on locally stored machine-learning models, processed datasets and policy resources.

Missing files or unavailable dependencies may affect endpoint execution.

## 6. Recommended Improvements

1. Perform repeated API tests to obtain more reliable latency measurements.
2. Add automated endpoint tests covering valid and invalid inputs.
3. Test concurrent requests and application behaviour under load.
4. Add structured error logging and monitoring.
5. Validate the availability of required model and data files during application startup.
6. Monitor endpoint response times and failures after deployment.

## 7. Overall Assessment

The FastAPI application successfully passed all nine valid requests and rejected all three tested invalid requests with HTTP 422 responses.

The three endpoints demonstrated their intended functionality in the recorded tests.

However, the limited number of requests and observed response-time variation mean that these results should be considered basic functional and performance evidence rather than proof of production-scale reliability.

## 8. Conclusion

Part F successfully exposed refund-risk prediction, ticket classification and policy answering through FastAPI endpoints.

The recorded tests demonstrate successful endpoint execution, basic input validation and measurable response times.

Further automated testing, repeated performance measurements and concurrency testing are recommended before production deployment.

