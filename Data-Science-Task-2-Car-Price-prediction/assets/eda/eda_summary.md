# EDA summary

Rows: 15,231 | Columns: 14

## Descriptive statistics

|               |   count |      mean |       std |     min |       25% |       50% |      75% |          max |
|:--------------|--------:|----------:|----------:|--------:|----------:|----------:|---------:|-------------:|
| Vehicle_Age   |   15231 |      6.04 |      3.02 |     0   |      4    |      6    |      8   |     29       |
| Km_Driven     |   15231 |  55334.6  |  40676.3  |   100   |  30000    |  50000    |  70000   | 950000       |
| Km_Per_Year   |   15231 |   9803.7  |   7323.6  |   100   |   5833.33 |   8428.57 |  12168.2 | 295000       |
| Mileage_kmpl  |   15231 |     19.7  |      4.16 |     7.5 |     17    |     19.67 |     22.7 |     33.54    |
| Engine_cc     |   15231 |   1484.28 |    514.07 |   793   |   1197    |   1248    |   1582   |   5461       |
| Max_Power_bhp |   15231 |    100.4  |     41.9  |    38.4 |     74    |     88.5  |    117.3 |    500       |
| Seats         |   15231 |      5.33 |      0.81 |     2   |      5    |      5    |      5   |      9       |
| Selling_Price |   15231 | 767921    | 802733    | 40000   | 385000    | 556000    | 822000   |      1.3e+07 |

## Key observations

- **Typical price level** - The median listing costs ₹ 5.56 lakh while the average is ₹ 7.68 lakh. The average is higher because a small number of expensive premium cars pull it up (a right-skewed distribution).
- **Brand patterns** - Maruti is the most listed brand (32% of cars). Among brands with 50+ listings, Land Rover has the highest median price (₹ 34.9 lakh) and Datsun the lowest (₹ 3.0 lakh).
- **Age lowers the price** - Car age and price are negatively related (Spearman correlation -0.48). Cars up to 3 years old have a median price of ₹ 7.55 lakh versus ₹ 4.00 lakh for 8-10-year-old cars - about 47% lower.
- **Kilometres driven** - Kilometres driven has a weak relationship with price (correlation -0.16). It overlaps with car age (correlation between the two: 0.58), so part of the 'more kilometres = lower price' pattern also reflects car age.
- **Power and engine size** - Maximum power (correlation 0.72) and engine size (0.64) both show a strong positive relationship with price: more powerful cars tend to cost more.
- **Fuel type** - Diesel cars have a median price of ₹ 7.00 lakh versus ₹ 4.60 lakh for petrol cars. Diesel cars in this data also have bigger engines (median 1498 cc vs 1197 cc), so the fuel type and the car size are mixed together in this comparison.
- **Transmission** - Automatic cars have a median price of ₹ 10.50 lakh, about 2.1x the ₹ 5.00 lakh for manual cars.
- **Seller type** - Dealer listings have a median of ₹ 5.90 lakh versus ₹ 5.10 lakh for individual sellers (median car age: 6 years for dealers, 5 years for individuals).