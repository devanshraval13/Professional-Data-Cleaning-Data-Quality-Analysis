import pandas as pd
import numpy as np
import random, string
np.random.seed(42)
random.seed(42)
n = 1000

genders = ['Male','male','MALE','M','Female','female','F','FEMALE','Other','other','Unknown','']
depts = ['Engineering','engineering','ENGINEERING','Sales','SALES','sales','HR','hr','H.R.','Marketing','marketing','Finance','finance','']
countries = ['USA','United States','US','U.S.A','India','INDIA','india','UK','United Kingdom','U.K.','Canada','CANADA','canada','Germany','germany','GERMANY']

def rand_email(name):
    domains=['gmail.com','yahoo.com','outlook.com','company.com','']
    d=random.choice(domains)
    if not d: return ''
    return f"{name.lower().replace(' ','.')}{random.randint(1,99)}@{d}"

def rand_phone():
    opts=[f"+1-{random.randint(200,999)}-{random.randint(100,999)}-{random.randint(1000,9999)}",
          f"({random.randint(200,999)}) {random.randint(100,999)}-{random.randint(1000,9999)}",
          f"{random.randint(2000000000,9999999999)}",f"N/A","","555-CALL-NOW"]
    return random.choice(opts)

def rand_date(start='2015-01-01',end='2023-12-31'):
    s=pd.Timestamp(start); e=pd.Timestamp(end)
    return s + pd.Timedelta(days=random.randint(0,(e-s).days))

def fmt_date(d):
    fmts=['%Y-%m-%d','%d/%m/%Y','%m-%d-%Y','%B %d, %Y','%d-%b-%Y']
    return d.strftime(random.choice(fmts)) if random.random()>0.05 else ''

names=['Alice Johnson','Bob Smith','Carol Williams','David Brown','Eva Martinez',
       'Frank Wilson','Grace Lee','Henry Taylor','Iris Anderson','Jack Thomas']
first=['James','Mary','John','Patricia','Robert','Jennifer','Michael','Linda','William','Barbara',
       'Richard','Susan','Joseph','Jessica','Thomas','Sarah','Charles','Karen','Christopher','Lisa']
last=['Smith','Johnson','Williams','Brown','Jones','Garcia','Miller','Davis','Wilson','Moore']
all_names=[f"{random.choice(first)} {random.choice(last)}" for _ in range(n)]

salaries=np.random.normal(65000,20000,n)
salaries[np.random.choice(n,30,replace=False)]=-np.abs(np.random.normal(50000,10000,30))
salaries[np.random.choice(n,20,replace=False)]=np.random.normal(500000,50000,20)
salary_fmt=[]
for s in salaries:
    r=random.random()
    if r<0.1: salary_fmt.append('')
    elif r<0.2: salary_fmt.append(f"${s:,.0f}")
    elif r<0.3: salary_fmt.append(f"${s:.2f}")
    elif r<0.05: salary_fmt.append('N/A')
    else: salary_fmt.append(round(s,2))

ages=np.random.randint(18,65,n).astype(float)
ages[np.random.choice(n,50,replace=False)]=np.nan
ages[np.random.choice(n,10,replace=False)]=np.random.choice([-5,150,999,0],10)

exp=np.random.randint(0,40,n).astype(float)
exp[np.random.choice(n,40,replace=False)]=np.nan

perf=np.random.choice(['Excellent','Good','Average','Poor','excellent','GOOD','good','average','poor','N/A','','5','4','3'],n)
active=np.random.choice(['Yes','No','TRUE','FALSE','1','0','yes','no','True','False',True,False,np.nan],n)
satisfaction=np.random.uniform(1,10,n)
satisfaction[np.random.choice(n,30,replace=False)]=np.random.choice([-1,11,99],30)

df=pd.DataFrame({
    'employee_id':[f"EMP{str(i).zfill(4)}" if random.random()>0.05 else f"emp{i}" for i in range(1,n+1)],
    'full_name':all_names,
    'email':[rand_email(n_) for n_ in all_names],
    'phone':[rand_phone() for _ in range(n)],
    'age':ages,
    'gender':[random.choice(genders) for _ in range(n)],
    'department':[random.choice(depts) for _ in range(n)],
    'country':[random.choice(countries) for _ in range(n)],
    'salary':salary_fmt,
    'years_experience':exp,
    'hire_date':[fmt_date(rand_date()) for _ in range(n)],
    'performance_rating':perf,
    'is_active':active,
    'satisfaction_score':satisfaction,
    'postal_code':[random.choice([f"{random.randint(10000,99999)}",f"{random.randint(10000,99999)}-{random.randint(1000,9999)}","N/A","","XXXXX"]) for _ in range(n)]
})

# Add duplicates
dups=df.sample(50)
df=pd.concat([df,dups],ignore_index=True)
# Partial dups
pdups=df.sample(20).copy()
pdups['email']=pdups['email'].apply(lambda x: x.upper() if x else x)
df=pd.concat([df,pdups],ignore_index=True)

df.to_csv('data_cleaning_project\data/raw_dataset.csv',index=False)
print(f"Dataset created: {df.shape}")
