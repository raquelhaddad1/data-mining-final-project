from pyspark import SparkContext, SparkConf
from datetime import datetime
import xgboost as xgb
import numpy as np
import json
import csv
import math
import time
import sys
import os

"""
Method Description:
This hybrid recommendation system combines collaborative filtering (CF) with a model-based approach using XGBoost to predict Yelp star ratings. 
For CF, I employ item-based collaborative filtering, where the prediction for a user-item pair is computed using the weighted average of the user's ratings on similar items. 
Similarity is calculated via baseline-adjusted cosine similarity, with shrinkage applied to reduce the impact of low-overlap pairs.
The model-based component is implemented using `xgb.XGBRegressor` with objective set to "reg:linear". 
The features fed into the model include user statistics (e.g., average stars, review count, yelping age), business attributes (e.g., categories, stars, hours open, number of check-ins, number of photos), and additional context features (e.g., true attribute flags, weekend open flag, review length, drink photo count, review frequency, and user's peak review month normalized). 
These features were engineered to enhance the model's contextual understanding of user and business behavior, reducing underfitting and improving prediction generalization.
The final prediction is a weighted average of the CF and XGBoost predictions with `alpha=0.1` for CF and `1-alpha` for the model.

Error Distribution:
>=0 and <1: 101940  
>=1 and <2: 33133 
>=2 and <3: 6195 
>=3 and <4: 776 
>=4: 0  

RMSE:
0.9804

Execution Time:
83.08s
"""

def parse_line(line):
    parts = line.strip().split(",")
    if len(parts) != 3:
        return None
    try:
        return parts[0], parts[1], float(parts[2])
    except:
        return None

def parse_test_line(line):
    parts = line.strip().split(",")
    if len(parts) < 2:
        return None
    return parts[0], parts[1]

def load_json_to_rdd(file_path, sc):
    return sc.textFile(file_path).map(lambda line: json.loads(line))

def compute_cf_rating(user, item, user_item_ratings, item_user_ratings, user_avg_ratings, global_avg_rating, business_avg_ratings, top_n=30, shrinkage=35): # 30, 35
    if user not in user_item_ratings:
        return business_avg_ratings.get(item, global_avg_rating)

    if item not in item_user_ratings:
        return user_avg_ratings.get(user, global_avg_rating)

    rated_items = user_item_ratings[user]
    similarities = []

    item_avg = business_avg_ratings.get(item, global_avg_rating)
    user_avg = user_avg_ratings.get(user, global_avg_rating)

    for other_item, rating in rated_items.items():
        if other_item == item or other_item not in item_user_ratings:
            continue

        sim = compute_item_similarity(item, other_item, item_user_ratings, business_avg_ratings, user_avg_ratings, global_avg_rating, shrinkage)
        if sim > 0.01:
            other_item_avg = business_avg_ratings.get(other_item, global_avg_rating)
            baseline = (user_avg + other_item_avg) / 2
            norm_rating = rating - baseline
            similarities.append((sim, norm_rating))

    if not similarities:
        return (user_avg + item_avg) / 2

    similarities.sort(reverse=True, key=lambda x: x[0])
    top_similarities = similarities[:top_n]

    weighted_sum = sum(sim * norm_rating for sim, norm_rating in top_similarities)
    sim_sum = sum(abs(sim) for sim, _ in top_similarities)

    if sim_sum == 0:
        return (user_avg + item_avg) / 2

    prediction = (user_avg + item_avg) / 2 + (weighted_sum / sim_sum)
    return min(5.0, max(1.0, prediction))

def compute_item_similarity(item1, item2, item_user_ratings, business_avg_ratings, user_avg_ratings, global_avg_rating, shrinkage=35):
    if item1 not in item_user_ratings or item2 not in item_user_ratings:
        return 0

    users1 = item_user_ratings[item1]
    users2 = item_user_ratings[item2]

    common_users = set(users1.keys()).intersection(set(users2.keys()))
    if not common_users:
        return 0

    item1_avg = business_avg_ratings.get(item1, global_avg_rating)
    item2_avg = business_avg_ratings.get(item2, global_avg_rating)

    r1 = []
    r2 = []
    for user in common_users:
        user_avg = user_avg_ratings.get(user, global_avg_rating)
        baseline1 = (user_avg + item1_avg) / 2
        baseline2 = (user_avg + item2_avg) / 2
        r1.append(users1[user] - baseline1)
        r2.append(users2[user] - baseline2)

    numerator = sum(a * b for a, b in zip(r1, r2))
    denominator1 = math.sqrt(sum(a ** 2 for a in r1))
    denominator2 = math.sqrt(sum(b ** 2 for b in r2))

    if denominator1 == 0 or denominator2 == 0:
        return 0

    similarity = numerator / (denominator1 * denominator2)
    adjusted_sim = (len(common_users) / (len(common_users) + shrinkage)) * similarity
    return adjusted_sim

def train_xgb_model(train_data):
    y = np.array([x[2] for x in train_data], dtype=np.float32)
    X = np.array([x[3:] for x in train_data], dtype=np.float32)
    model = xgb.XGBRegressor(
        objective="reg:linear", 
        n_estimators=300, 
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=0.8,
        reg_alpha=0.1,
        min_child_weight=5,
        gamma=0.1
        )
    model.fit(X, y)
    return model

def safe_price(attr):
    if isinstance(attr, dict):
        return float(attr.get("RestaurantsPriceRange2", 2) or 2)
    return 2.0

def compute_rmse(predictions, ground_truth_path):
    true_ratings = {}
    with open(ground_truth_path, 'r') as f:
        reader = csv.reader(f)
        next(reader)  # skip header
        for row in reader:
            if len(row) < 3:
                continue
            user_id, business_id, rating = row
            try:
                true_ratings[(user_id, business_id)] = float(rating)
            except:
                continue

    squared_errors = []
    for user_id, business_id, pred in predictions:
        true = true_ratings.get((user_id, business_id))
        if true is not None:
            squared_errors.append((pred - true) ** 2)

    if not squared_errors:
        print("No overlapping predictions with ground truth.")
        return None

    rmse = math.sqrt(sum(squared_errors) / len(squared_errors))
    return rmse

def compute_error_distribution(predictions, ground_truth_path):
    true_ratings = {}
    with open(ground_truth_path, 'r') as f:
        reader = csv.reader(f)
        next(reader)  # skip header
        for row in reader:
            if len(row) < 3:
                continue
            user_id, business_id, rating = row
            try:
                true_ratings[(user_id, business_id)] = float(rating)
            except:
                continue

    error_buckets = {
        ">=0 and <1": 0,
        ">=1 and <2": 0,
        ">=2 and <3": 0,
        ">=3 and <4": 0,
        ">=4": 0
    }

    for user_id, business_id, pred in predictions:
        true = true_ratings.get((user_id, business_id))
        if true is not None:
            error = abs(pred - true)
            if error < 1:
                error_buckets[">=0 and <1"] += 1
            elif error < 2:
                error_buckets[">=1 and <2"] += 1
            elif error < 3:
                error_buckets[">=2 and <3"] += 1
            elif error < 4:
                error_buckets[">=3 and <4"] += 1
            else:
                error_buckets[">=4"] += 1

    return error_buckets

def yelp_age(date_str):
    try:
        return (datetime(2025, 1, 1) - datetime.strptime(date_str, "%Y-%m-%d")).days
    except:
        return 0
    
def count_categories(cats):
    if isinstance(cats, str):
        return len(cats.split(','))
    return 0

def compute_open_hours(hours_dict):
    if not isinstance(hours_dict, dict):
        return 0
    total = 0
    for time_str in hours_dict.values():
        try:
            open_t, close_t = time_str.split('-')
            total += int(close_t.split(':')[0]) - int(open_t.split(':')[0])
        except:
            continue
    return total

def count_true_attributes(attr_dict):
    if not isinstance(attr_dict, dict):
        return 0
    return sum(1 for v in attr_dict.values() if isinstance(v, str) and v.lower() == 'true')

def safe_float(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0

def is_open_weekend(hours):
    if not isinstance(hours, dict): return 0
    return int("Saturday" in hours or "Sunday" in hours)

def days_between(d1, d2):
    return abs((d2 - d1).days)

def parse_review_date(s):
    try:
        return datetime.strptime(s, "%Y-%m-%d")
    except:
        return None

def main():
    start = time.time()
    conf = SparkConf().setAppName("HybridRecommendation").setMaster("local[*]")
    sc = SparkContext(conf=conf)
    sc.setLogLevel("ERROR")

    folder = sys.argv[1]
    test_file = sys.argv[2]
    output_file = sys.argv[3]
    alpha = 0.1  # Weight for CF; (1-alpha) for model

    train_rdd = sc.textFile(os.path.join(folder, "yelp_train.csv")).filter(lambda x: not x.startswith("user_id"))
    train_data = train_rdd.map(parse_line).filter(lambda x: x is not None)

    user_json = load_json_to_rdd(os.path.join(folder, "user.json"), sc)
    business_json = load_json_to_rdd(os.path.join(folder, "business.json"), sc)
    checkin_json = load_json_to_rdd(os.path.join(folder, "checkin.json"), sc)
    photo_json = load_json_to_rdd(os.path.join(folder, "photo.json"), sc)
    tip_json = load_json_to_rdd(os.path.join(folder, "tip.json"), sc)
    review_json = load_json_to_rdd(os.path.join(folder, "review_train.json"), sc)

    # Build feature maps
    user_features = user_json.map(lambda x: (
        x["user_id"], (
            float(x.get("average_stars", 3.5)), 
            int(x.get("review_count", 0)),
            int(x.get("fans", 0)),
            yelp_age(x.get("yelping_since", "2020-01-01")),
            int(x.get("useful", 0)),
            int(x.get("cool", 0)),
            int(x.get("funny", 0))
        )
    )).collectAsMap()
    
    business_features = business_json.map(lambda x: (
        x["business_id"], (
            int(x.get("review_count", 0)),
            int(x.get("is_open", 1)),
            float(x.get("stars", 3.5)),
            safe_price(x.get("attributes", {})),
            count_categories(x.get("categories", ""))
        )
    )).collectAsMap()

    total_checkins = checkin_json.map(lambda x: (x["business_id"], sum(x.get("time", {}).values()))).collectAsMap()

    photo_counts = photo_json.map(lambda x: (x["business_id"], 1)) \
                         .reduceByKey(lambda a, b: a + b) \
                         .collectAsMap()
    
    user_tip_counts = tip_json.map(lambda x: (x["user_id"], 1)) \
                             .reduceByKey(lambda a, b: a + b) \
                             .collectAsMap()
    
    business_tip_counts = tip_json.map(lambda x: (x["business_id"], 1)) \
                                  .reduceByKey(lambda a, b: a + b) \
                                  .collectAsMap()
    
    user_review_lengths = review_json.map(lambda x: (x["user_id"], len(x.get("text", "")))) \
                                 .groupByKey() \
                                 .mapValues(lambda texts: sum(texts) / len(texts)) \
                                 .collectAsMap()

    business_review_lengths = review_json.map(lambda x: (x["business_id"], len(x.get("text", "")))) \
                                     .groupByKey() \
                                     .mapValues(lambda texts: sum(texts) / len(texts)) \
                                     .collectAsMap()
    
    business_open_hours = business_json.map(lambda x: (x["business_id"], compute_open_hours(x.get("hours", {})))).collectAsMap()

    business_true_flags = business_json.map(lambda x: (x["business_id"], count_true_attributes(x.get("attributes", {})))).collectAsMap()

    drink_photo_counts = photo_json.filter(lambda x: x.get("label") == "drink") \
                              .map(lambda x: (x["business_id"], 1)) \
                              .reduceByKey(lambda a, b: a + b) \
                              .collectAsMap()
    
    business_location = business_json.map(lambda x: (x["business_id"],(safe_float(x.get("latitude", 0)), safe_float(x.get("longitude", 0))))).collectAsMap()

    weekend_open = business_json.map(lambda x: (x["business_id"], is_open_weekend(x.get("hours", {})))).collectAsMap()

    biz_review_dates = review_json.map(lambda x: (x["business_id"], parse_review_date(x.get("date", "")))) \
                              .filter(lambda x: x[1] is not None) \
                              .groupByKey() \
                              .mapValues(lambda dates: (
                                  len(dates) / days_between(min(dates), max(dates)) if days_between(min(dates), max(dates)) > 0 else 0.0
                              )).collectAsMap()
    
    user_months = review_json.map(lambda x: (x["user_id"], parse_review_date(x.get("date", "")))) \
                         .filter(lambda x: x[1] is not None) \
                         .mapValues(lambda d: d.month) \
                         .groupByKey() \
                         .mapValues(lambda months: max(set(months), key=lambda m: sum(1 for x in months if x == m))) \
                         .collectAsMap()

    # CF data structures
    user_item_ratings = train_data.map(lambda x: (x[0], (x[1], x[2]))).groupByKey().mapValues(dict).collectAsMap()
    item_user_ratings = train_data.map(lambda x: (x[1], (x[0], x[2]))).groupByKey().mapValues(dict).collectAsMap()
    user_avg_ratings = train_data.map(lambda x: (x[0], x[2])).groupByKey().mapValues(lambda vals: sum(vals) / len(vals)).collectAsMap()
    business_avg_ratings = train_data.map(lambda x: (x[1], x[2])).groupByKey().mapValues(lambda vals: sum(vals) / len(vals)).collectAsMap()
    global_avg = train_data.map(lambda x: x[2]).mean()

    # Train XGBoost
    xgb_train = train_data.map(lambda x: (
        x[0], x[1], x[2],
        *user_features.get(x[0], (3.5, 0, 0, 1000, 0, 0, 0)),
        *business_features.get(x[1], (0, 1, 3.5, 2.0)),
        photo_counts.get(x[1], 0),
        total_checkins.get(x[1], 0),
        user_features.get(x[0], (3.5, 0, 0, 1000, 0, 0, 0))[1] / (user_features.get(x[0], (3.5, 0, 0, 1000, 0, 0, 0))[3] + 1), # review_count / yelp_age
        user_tip_counts.get(x[0], 0),
        business_tip_counts.get(x[1], 0),
        user_review_lengths.get(x[0], 0),
        business_review_lengths.get(x[1], 0),
        business_open_hours.get(x[1], 0),
        business_true_flags.get(x[1], 0),
        drink_photo_counts.get(x[1], 0),
        business_location.get(x[1], (0.0, 0.0))[0],
        business_location.get(x[1], (0.0, 0.0))[1],
        weekend_open.get(x[1], 0),
        user_features.get(x[0], (3.5, 0, 0, 1000, 0, 0, 0))[4] / (user_features.get(x[0], (3.5, 0, 0, 1000, 1, 1, 1))[1] + 1),
        biz_review_dates.get(x[1], 0.0),
        user_months.get(x[0], 6) / 12.0
    )).collect()

    model = train_xgb_model(xgb_train)

    # Predict on test
    test_rdd = sc.textFile(test_file).filter(lambda x: not x.startswith("user_id")).map(parse_test_line).filter(lambda x: x is not None)
    test_list = test_rdd.collect()

    results = []
    for user, item in test_list:
        cf_pred = compute_cf_rating(user, item, user_item_ratings, item_user_ratings, user_avg_ratings, global_avg, business_avg_ratings)
        user_f = user_features.get(user, (3.5, 0, 0, 1000, 0, 0, 0))
        biz_f = business_features.get(item, (0, 1, 3.5, 2.0, 0))
        photo = photo_counts.get(item, 0)
        checkin = total_checkins.get(item, 0)
        lat, lon = business_location.get(item, (0.0, 0.0))
        weekend = weekend_open.get(item, 0)
        useful_ratio = user_f[4] / (user_f[1] + 1)
        features = np.array([[
            *user_f, *biz_f, photo, checkin,
            user_f[1] / (user_f[3] + 1),
            user_tip_counts.get(user, 0),
            business_tip_counts.get(item, 0),
            user_review_lengths.get(user, 0),
            business_review_lengths.get(item, 0),
            business_open_hours.get(item, 0),
            business_true_flags.get(item, 0),
            drink_photo_counts.get(item, 0),
            lat, lon, weekend, useful_ratio,
            biz_review_dates.get(item, 0.0),
            user_months.get(user, 6) / 12.0
        ]], dtype=np.float32)
        model_pred = model.predict(features)[0]
        final_pred = alpha * cf_pred + (1 - alpha) * model_pred
        results.append((user, item, final_pred))

    with open(output_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["user_id", "business_id", "prediction"])
        writer.writerows(results)

    print(f"Hybrid predictions written to {output_file} in {(time.time() - start):.2f} seconds")
    # Compute and print RMSE
    rmse = compute_rmse(results, test_file)
    if rmse is not None:
        print(f"RMSE: {rmse:.4f}")

    # Compute and print Error Distribution
    error_distribution = compute_error_distribution(results, test_file)
    print("Error Distribution:")
    for k, v in error_distribution.items():
        print(f"{k}: {v}")

    sc.stop()

if __name__ == "__main__":
    main()
