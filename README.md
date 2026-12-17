# StockForecast

Университетски курсов проект по „Представяне и моделиране на знания“ в Технически университет – София.

Експериментално сравнение на naive, ARIMA и ARIMAX при прогнозиране на цени на акции, ETF и криптовалути. Прогнозите се сравняват с реалните исторически цени чрез MAE, RMSE и графики.

## Стартиране

Инсталирай библиотеките от `requirements.txt` и задай собствен ключ за Twelve Data чрез променливата `TWELVE_DATA_API_KEY`.

```powershell
python -m pip install -r requirements.txt
python analyze_prices.py --ticker AAPL --download
python analyze_prices.py --ticker "SOL/USD" --download
```

Хранилището съдържа кода. Данните се изтеглят отделно, а генерираните резултати се записват локално. За месечния експеримент първо се изтеглят данните за седемте акции и QQQ, описани в `monthly_backtest.py`.
