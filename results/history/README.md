# Earlier local pytest logs

Use [the combined verification record](../tests.txt) for the latest audited run. These unmodified historical summaries identify the commits that stored them. They did not record a tested SHA or run date.

| Stored in | Scope | Summary |
|---|---|---|
| 22b51cb | Forecast module before weather tests | [16 passed](forecast-16.txt) |
| 85a85e2 | Forecast and weather modules before two freshness cases | [22 passed](combined-22.txt) |
| 7e6fe38 | Both modules including freshness cases | [24 passed](combined-24.txt) |

The latter two versions originally shared the path results/weather/tests.txt. They include the forecast cases. Adding them to the earlier count would double-count tests.
