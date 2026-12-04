# %% [markdown]
# # Automobile insurance claim frequency: EDA
# DAT490 | Sang Hoon Byeon and Sang In Byeon
#
# EDA of the freMTPL2freq export from CASdatasets. The data audit uses the whole
# file; everything else uses the training split only.
#
# Run from the repository root: python eda/eda.py

# %%
from pathlib import Path
import argparse
import hashlib
import gzip
import json
import platform
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sklearn
from sklearn.model_selection import GroupShuffleSplit
try:
    from IPython.display import display, Image
except ImportError:
    display = print

if 'ipykernel' in sys.modules:
    DATA_PATH = Path('../data/raw/freMTPL2freq.csv')
    OUT = Path('.')
else:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default=str(here.parent / 'data' / 'raw' / 'freMTPL2freq.csv'))
    parser.add_argument('--out', default=str(here))
    args = parser.parse_args()
    DATA_PATH, OUT = Path(args.data), Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
(OUT / 'tables').mkdir(exist_ok=True)
(OUT / 'figures').mkdir(exist_ok=True)
SEED = 490
RISK = ['VehPower','VehAge','DrivAge','BonusMalus','VehBrand',
        'VehGas','Area','Density','Region']
NUM = ['VehPower','VehAge','DrivAge','BonusMalus','Density']
TEAL, GOLD = '#147b8b', '#d88729'
LABELS = {'VehPower':'Vehicle power','VehAge':'Vehicle age (years)',
 'DrivAge':'Driver age (years)','BonusMalus':'Bonus-malus','Density':'Population density',
 'VehBrand':'Vehicle brand','VehGas':'Fuel type','Area':'Area: rural (A) to urban (F)',
 'DriverAgeBand':'Driver age (years)','BonusBand':'Bonus-malus',
 'VehicleAgeBand':'Vehicle age (years)','DensityBand':'Population density (inhabitants / km2)',
 'ExposureBand':'Coverage duration'}
plt.rcParams.update({'font.size':10, 'axes.spines.top':False,
    'axes.spines.right':False,'axes.titleweight':'bold', 'figure.dpi':110,
    'savefig.dpi':180, 'axes.labelcolor':'#223944'})
def save_table(frame, name):
    frame.to_csv(OUT / 'tables' / (name + '.csv'), index=True)
def save_plot(fig, name):
    fig.savefig(OUT / 'figures' / (name + '.png'), bbox_inches='tight', facecolor='white')
    plt.close(fig)
    if 'ipykernel' in sys.modules:
        display(Image(filename=str(OUT / 'figures' / (name + '.png'))))

# %% [markdown]
# ## 1. Load and check the raw file
# IDpol is only an ID. Unusual values (exposure over a year, many claims, very
# old cars) are flagged but kept.

# %%
raw = pd.read_csv(DATA_PATH)
assert list(raw.columns) == ['IDpol','ClaimNb','Exposure'] + RISK
missing = raw.isna().sum()
blank = pd.Series({c: int(raw[c].astype(str).str.strip().eq('').sum()) for c in raw})
invalid_exposure = ~np.isfinite(raw.Exposure) | (raw.Exposure <= 0)
invalid_claims = (~np.isfinite(raw.ClaimNb) | (raw.ClaimNb < 0)
                  | (raw.ClaimNb != np.floor(raw.ClaimNb)))
audit = {
    'rows':len(raw),'columns':len(raw.columns),'missing_cells':int(missing.sum()),
    'blank_cells':int(blank.sum()),'exact_duplicate_rows':int(raw.duplicated().sum()),
    'duplicate_IDpol':int(raw.IDpol.duplicated().sum()),
    'invalid_exposure':int(invalid_exposure.sum()),'invalid_claim_count':int(invalid_claims.sum()),
    'exposure_over_one':int((raw.Exposure > 1).sum()),
    'exposure_below_month':int((raw.Exposure < 1/12).sum()),
    'vehicle_age_over_50':int((raw.VehAge > 50).sum()),
    'vehicle_age_100':int((raw.VehAge == 100).sum()),
    'driver_age_100':int((raw.DrivAge == 100).sum()),
    'claims_over_five':int((raw.ClaimNb > 5).sum()),
    'regions':int(raw.Region.nunique())}
assert audit['missing_cells'] == 0 and audit['blank_cells'] == 0
assert audit['invalid_exposure'] == 0 and audit['invalid_claim_count'] == 0
assert audit['duplicate_IDpol'] == 0 and audit['exact_duplicate_rows'] == 0
assert (raw.IDpol == np.floor(raw.IDpol)).all()
df = raw.copy()
df['IDpol'] = df.IDpol.astype('int64')
for c in ['VehBrand','VehGas','Region']:
    df[c] = df[c].astype('category')
df['Area'] = pd.Categorical(df.Area, categories=list('ABCDEF'), ordered=True)
assert df.Area.notna().all()
quality = pd.DataFrame({'dtype_raw':raw.dtypes.astype(str), 'dtype_prepared':df.dtypes.astype(str),
                        'missing':missing,'blank':blank,'unique':raw.nunique()})
save_table(quality,'column_audit')
save_table(pd.Series(audit,name='value').to_frame(),'raw_audit')
display(pd.Series(audit,name='value').to_frame())

# %% [markdown]
# ## 2. Train/test split
# Records with the same nine risk characteristics form one group, and each
# group goes all to train or all to test (20% of the groups held out, seed 490).

# %%
groups = df.groupby(RISK, sort=True, observed=True, dropna=False).ngroup()
itr, ite = next(GroupShuffleSplit(n_splits=1,test_size=.20,random_state=SEED)
                .split(df, groups=groups))
assert set(groups.iloc[itr]).isdisjoint(set(groups.iloc[ite]))
train = df.iloc[itr].copy()
manifest = pd.DataFrame({'IDpol':df.IDpol,'risk_group':groups,'partition':'train'})
manifest.loc[ite,'partition']='test'
manifest_bytes = manifest.to_csv(index=False).encode('utf-8')
(OUT/'split_manifest.csv.gz').write_bytes(gzip.compress(manifest_bytes,mtime=0))
split = {'seed':SEED,'train_rows':len(itr),'test_rows':len(ite),
         'risk_groups':int(groups.nunique()),'train_groups':int(groups.iloc[itr].nunique()),
         'test_groups':int(groups.iloc[ite].nunique()),
         'rows_in_repeated_profiles':int(groups.duplicated(keep=False).sum()),
         'largest_profile_group':int(groups.value_counts().max()),'overlapping_groups':0}
display(pd.Series(split,name='value').to_frame())

# %% [markdown]
# ## 3. Target and exposure
# Group frequency = sum(ClaimNb) / sum(Exposure). These are crude rates, not
# adjusted effects.

# %%
train['Frequency'] = train.ClaimNb / train.Exposure
overall = 100 * train.ClaimNb.sum() / train.Exposure.sum()
metrics = {'train_claims':int(train.ClaimNb.sum()),'train_policy_years':float(train.Exposure.sum()),
           'claims_per_100_py':float(overall),'zero_claim_pct':float(100*train.ClaimNb.eq(0).mean()),
           'mean_exposure':float(train.Exposure.mean()),'median_exposure':float(train.Exposure.median()),
           'median_density':float(train.Density.median()),
           'unweighted_mean_rate_per_100':float(100*train.Frequency.mean())}
summary = train[['ClaimNb','Exposure']+NUM].describe(percentiles=[.01,.25,.5,.75,.95,.99]).T
save_table(summary,'numeric_summary')
claim_dist = train.ClaimNb.value_counts().sort_index().rename('records').to_frame()
claim_dist['pct'] = 100 * claim_dist.records / len(train)
save_table(claim_dist,'claim_distribution')
display(summary.round(3));display(pd.Series(metrics,name='value').to_frame())
fig, ax = plt.subplots(1,2,figsize=(10,3.8))
claim_dist.records.plot.bar(ax=ax[0],color=TEAL,logy=True)
ax[0].set(title='Claim count distribution',xlabel='Claims during coverage',ylabel='Training records (log scale)')
ax[0].tick_params(axis='x',rotation=0)
ax[1].hist(train.Exposure,bins=np.linspace(0,2.05,42),color=TEAL)
ax[1].set(title='Exposure distribution',xlabel='Insured time (years)',ylabel='Training records')
fig.tight_layout();save_plot(fig,'01_target_exposure')

# %% [markdown]
# ## 4. Distributions and crude rates
# The bins are only for the plots.

# %%
bins = {
 'DriverAgeBand':('DrivAge',[17,24,34,44,54,64,74,100],['18-24','25-34','35-44','45-54','55-64','65-74','75-100']),
 'BonusBand':('BonusMalus',[49,50,64,79,99,100,np.inf],['50','51-64','65-79','80-99','100','101+']),
 'VehicleAgeBand':('VehAge',[-1,0,4,9,14,19,29,100],['0','1-4','5-9','10-14','15-19','20-29','30-100']),
 'PowerBand':('VehPower',[3,5,7,9,15],['4-5','6-7','8-9','10-15']),
 'DensityBand':('Density',[0,99,499,1999,4999,np.inf],['1-99','100-499','500-1,999','2,000-4,999','5,000+']),
 'ExposureBand':('Exposure',[0,1/12,.25,.5,1,np.inf],['<=1 month','1-3 months','3-6 months','6-12 months','>1 year'])}
for name,(col,edges,labels) in bins.items():
    train[name]=pd.cut(train[col],edges,labels=labels,include_lowest=True)
    assert train[name].notna().all()
def rate_table(col):
    tab=train.groupby(col,observed=True).agg(records=('ClaimNb','size'),
        claims=('ClaimNb','sum'),policy_years=('Exposure','sum'))
    tab['claims_per_100_py']=100*tab.claims/tab.policy_years
    tab['exposure_pct']=100*tab.policy_years/train.Exposure.sum()
    assert tab.records.sum()==len(train)
    assert tab.claims.sum()==train.ClaimNb.sum()
    assert np.isclose(tab.policy_years.sum(),train.Exposure.sum())
    save_table(tab,'rates_'+col)
    return tab
tabs={c:rate_table(c) for c in list(bins)+['VehPower','VehBrand','VehGas','Area','Region']}
# brands have no natural order; sorting by number just makes the table easier to read
tabs['VehBrand']=tabs['VehBrand'].loc[sorted(tabs['VehBrand'].index,key=lambda v:int(v[1:]))]
save_table(tabs['VehBrand'],'rates_VehBrand')

fig,axes=plt.subplots(2,3,figsize=(10,6.5))
for ax,c in zip(axes.flat,NUM):
    values=np.log10(train[c]) if c=='Density' else train[c]
    # one bin per integer value, so no bin gets two ages
    edges=35 if c=='Density' else np.arange(train[c].min()-.5,train[c].max()+1.5,1)
    ax.hist(values,bins=edges,color=TEAL)
    ax.set(title=LABELS[c],xlabel='log10 inhabitants / km2' if c=='Density' else LABELS[c],ylabel='Training records')
    if c in ['VehAge','BonusMalus']:ax.set_yscale('log');ax.set_ylabel('Training records (log scale)')
axes.flat[-1].axis('off');axes.flat[-1].text(.03,.8,'Training data only\n\nAll values retained.\nDensity uses log10 for display.\nVehicle-age and bonus-malus\ncounts use a log scale.',va='top')
fig.tight_layout();save_plot(fig,'02_numeric_distributions')

fig,axes=plt.subplots(1,3,figsize=(10,3.5))
for ax,c in zip(axes,['VehBrand','VehGas','Area']):
    tabs[c].records.plot.bar(ax=ax,color=TEAL)
    ax.set(title=LABELS[c],xlabel='',ylabel='Training records')
    ax.tick_params(axis='x',rotation=45 if c=='VehBrand' else 0)
fig.tight_layout();save_plot(fig,'03_category_distributions')

def rate_panels(cols,name):
    fig,axes=plt.subplots(len(cols),2,figsize=(10,2.6*len(cols)),squeeze=False)
    for i,c in enumerate(cols):
        t=tabs[c]; xx=np.arange(len(t))
        axes[i,0].plot(xx,t.claims_per_100_py,'o' if c in ['VehBrand','VehGas'] else 'o-',color=TEAL)
        axes[i,0].axhline(overall,color=GOLD,ls='--',lw=1)
        axes[i,0].set_xticks(xx,t.index.astype(str),rotation=25,ha='right')
        axes[i,0].set(title=LABELS[c],ylabel='Claims / 100 policy-years',ylim=(0,1.17*max(overall,t.claims_per_100_py.max())))
        axes[i,1].bar(xx,t.policy_years/1000,color=TEAL)
        axes[i,1].set_xticks(xx,t.index.astype(str),rotation=25,ha='right')
        axes[i,1].set(title='Exposure supporting each rate',ylabel='Thousand policy-years')
    fig.tight_layout();save_plot(fig,name)
rate_panels(['DriverAgeBand','BonusBand'],'04_driver_rates')
rate_panels(['VehicleAgeBand','VehPower'],'05_vehicle_rates')
rate_panels(['VehBrand','VehGas'],'06_brand_fuel_rates')
rate_panels(['Area','DensityBand'],'07_area_density_rates')
rate_panels(['ExposureBand'],'08_exposure_rates')

# %% [markdown]
# ## 5. Regions and correlations
# Old (pre-2016) regions. The correlations are between predictors only.

# %%
reg=tabs['Region'].sort_values('claims_per_100_py')
fig,axes=plt.subplots(1,2,figsize=(10,6.3),sharey=True)
yy=np.arange(len(reg));axes[0].scatter(reg.claims_per_100_py,yy,color=TEAL)
axes[0].axvline(overall,color=GOLD,ls='--');axes[0].set_yticks(yy,reg.index)
axes[0].set(xlabel='Claims / 100 policy-years',title='Observed frequency',xlim=(0,None))
axes[1].barh(yy,reg.policy_years/1000,color=TEAL)
axes[1].set(xlabel='Thousand policy-years',title='Regional exposure')
fig.tight_layout();save_plot(fig,'09_regions')
corr=train[NUM].corr(method='spearman');save_table(corr,'predictor_spearman')
fig,axes=plt.subplots(1,2,figsize=(10,4.3))
im=axes[0].imshow(corr,vmin=-1,vmax=1,cmap='RdBu_r')
axes[0].set_xticks(range(len(NUM)),[LABELS[c] for c in NUM],rotation=40,ha='right');axes[0].set_yticks(range(len(NUM)),[LABELS[c] for c in NUM])
for i in range(len(NUM)):
 for j in range(len(NUM)):axes[0].text(j,i,f'{corr.iloc[i,j]:.2f}',ha='center',va='center',fontsize=8,color='white' if abs(corr.iloc[i,j])>.65 else 'black')
axes[0].set_title('Predictor Spearman correlations');fig.colorbar(im,ax=axes[0],shrink=.7)
data=[np.log10(train.loc[train.Area==a,'Density']) for a in 'ABCDEF']
axes[1].boxplot(data,tick_labels=list('ABCDEF'),showfliers=False)
axes[1].set(title='Density within Area categories',xlabel='Area',ylabel='log10 inhabitants / km2')
fig.tight_layout();save_plot(fig,'10_predictor_relationships')
joint=train.groupby(['DriverAgeBand','PowerBand'],observed=True).agg(
    records=('ClaimNb','size'),claims=('ClaimNb','sum'),policy_years=('Exposure','sum'))
joint['claims_per_100_py']=100*joint.claims/joint.policy_years
save_table(joint,'age_power_joint')
rate=joint.claims_per_100_py.unstack(); exp=joint.policy_years.unstack()
shown=rate.where(exp>=500)
fig,ax=plt.subplots(figsize=(9,4.2)); im=ax.imshow(shown,cmap='YlOrRd',aspect='auto')
ax.set_xticks(range(len(rate.columns)),rate.columns);ax.set_yticks(range(len(rate.index)),rate.index)
for i in range(len(rate.index)):
 for j in range(len(rate.columns)):
    val=shown.iloc[i,j]
    ax.text(j,i,('Low exposure' if pd.isna(val) else f'{val:.1f}')+'\n'+f'{exp.iloc[i,j]:,.0f} PY',ha='center',va='center',fontsize=8)
ax.set(xlabel='Vehicle power group',ylabel='Driver age group',title='Joint crude frequency: driver age and vehicle power')
fig.colorbar(im,ax=ax,label='Claims / 100 policy-years');fig.tight_layout();save_plot(fig,'11_age_power')

# %% [markdown]
# ## 6. Sensitivity checks
# How much the training rate moves under a few cleaning choices. The main
# analysis keeps all rows.

# %%
scenarios=[]
for label,sub,cap in [
 ('Original values',train,False),
 ('Cap exposure at 1 year',train,True),
 ('Exclude records with >5 claims',train[train.ClaimNb<=5],False),
 ('Both cap and claim exclusion',train[train.ClaimNb<=5],True),
 ('Exclude vehicle ages >50',train[train.VehAge<=50],False),
 ('Exclude policy IDs <=24,500',train[train.IDpol>24500],False)]:
    e=sub.Exposure.clip(upper=1) if cap else sub.Exposure
    r=100*sub.ClaimNb.sum()/e.sum()
    scenarios.append([label,len(sub),int(sub.ClaimNb.sum()),e.sum(),r,100*(r/overall-1)])
sensitivity=pd.DataFrame(scenarios,columns=['scenario','records','claims','policy_years','claims_per_100_py','relative_change_pct']).set_index('scenario')
save_table(sensitivity,'sensitivity');display(sensitivity.round(4))
# the rates are almost the same, so plot the relative change instead
fig,ax=plt.subplots(figsize=(9,3.4))
changes=sensitivity.iloc[1:]
ax.barh(changes.index,changes.relative_change_pct,color=[GOLD if v<0 else TEAL for v in changes.relative_change_pct])
ax.axvline(0,color='#555555',lw=1)
ax.set(xlabel='Relative change in pooled claim frequency (%)',title='Sensitivity to processing choices: training data')
ax.invert_yaxis();ax.set_xlim(-.25,.25)
for i,v in enumerate(changes.relative_change_pct):
    ax.text(v+(.008 if v>=0 else -.008),i,f'{v:+.4f}%',ha='left' if v>=0 else 'right',va='center',fontsize=9)
fig.tight_layout();save_plot(fig,'12_sensitivity')

# %% [markdown]
# ## 7. Policy-ID check and region maps
# The lit review flagged policy IDs <= 24,500 (no matching severity records),
# so we check how much they change the rate. We don't have freMTPL2sev, so we
# can't confirm it.

# %%
id_rows=[]
for label,sub in [('ID <=24,500',train[train.IDpol<=24500]),
                  ('ID >24,500',train[train.IDpol>24500])]:
    id_rows.append([label,len(sub),int(sub.ClaimNb.sum()),sub.Exposure.sum(),
                   100*sub.ClaimNb.sum()/sub.Exposure.sum(),100*sub.Exposure.sum()/train.Exposure.sum()])
id_check=pd.DataFrame(id_rows,columns=['group','records','claims','policy_years','claims_per_100_py','exposure_pct']).set_index('group')
save_table(id_check,'policy_id_check');display(id_check.round(4))

# old INSEE region codes (the dataset spells the names without accents)
REGION_CODES={'Ile-de-France':'11','Champagne-Ardenne':'21','Picardie':'22',
 'Haute-Normandie':'23','Centre':'24','Basse-Normandie':'25','Bourgogne':'26',
 'Nord-Pas-de-Calais':'31','Lorraine':'41','Alsace':'42','Franche-Comte':'43',
 'Pays-de-la-Loire':'52','Bretagne':'53','Poitou-Charentes':'54','Aquitaine':'72',
 'Midi-Pyrenees':'73','Limousin':'74','Rhone-Alpes':'82','Auvergne':'83',
 'Languedoc-Roussillon':'91',"Provence-Alpes-Cotes-D'Azur":'93','Corse':'94'}
base=Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
boundary_path=base/'boundaries'/'regions-avant-redecoupage-2015.geojson'
geo=json.loads(boundary_path.read_text())
features={f['properties']['code']:f for f in geo['features']}
assert set(REGION_CODES)==set(tabs['Region'].index)
assert len(features)==len(REGION_CODES)==22 and set(features)==set(REGION_CODES.values())
crosswalk=pd.DataFrame([{'Region':name,'code':code,'boundary_name':features[code]['properties']['nom']}
                       for name,code in REGION_CODES.items()]).set_index('Region')
assert crosswalk.code.is_unique
save_table(crosswalk,'region_crosswalk')
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath
from matplotlib.colors import Normalize
# simple equirectangular projection (standard parallel 46.5 N), Corsica in its real position
xscale=np.cos(np.deg2rad(46.5))
fig,axes=plt.subplots(1,2,figsize=(10,5.6))
for ax,col,title,cmap_name in zip(axes,['claims_per_100_py','exposure_pct'],
 ['Observed claim frequency','Share of training exposure'],['YlOrRd','Blues']):
    table=tabs['Region'];norm=Normalize(table[col].min(),table[col].max());cmap=plt.get_cmap(cmap_name)
    for region,code in REGION_CODES.items():
        geom=features[code]['geometry'];polys=geom['coordinates'] if geom['type']=='MultiPolygon' else [geom['coordinates']]
        for poly in polys:
            vertices=[];codes=[]
            for ring in poly:
                points=np.asarray(ring,float);points[:,0]*=xscale
                vertices.extend(points.tolist());codes.extend([MplPath.MOVETO]+[MplPath.LINETO]*(len(points)-2)+[MplPath.CLOSEPOLY])
            ax.add_patch(PathPatch(MplPath(vertices,codes),facecolor=cmap(norm(table.loc[region,col])),edgecolor='white',lw=.65))
        # region code goes on the largest polygon
        ring=np.asarray(max(polys,key=lambda q:len(q[0]))[0]);xy=ring[:-1].mean(axis=0)
        ax.text(xy[0]*xscale,xy[1],code,fontsize=7,ha='center',va='center',
                color='black',bbox=dict(facecolor='white',alpha=.75,pad=.5,edgecolor='none'))
    ax.set_aspect('equal');ax.autoscale_view();ax.margins(.03);ax.axis('off');ax.set_title(title)
    sm=plt.cm.ScalarMappable(norm=norm,cmap=cmap)
    cb=fig.colorbar(sm,ax=ax,orientation='horizontal',fraction=.04,pad=.04)
    cb.set_label('Claims / 100 policy-years' if col=='claims_per_100_py' else 'Training exposure (%)')
fig.suptitle('Historical French regions: rates and sample support',fontsize=13,fontweight='bold')
fig.tight_layout(rect=(0,0,1,.92));save_plot(fig,'13_region_maps')
boundary_metadata={'source':'https://github.com/gregoiredavid/france-geojson',
 'file':'regions-avant-redecoupage-2015.geojson','accessed':'2026-10-05',
 'sha256':hashlib.sha256(boundary_path.read_bytes()).hexdigest(),
 'matched_regions':22,'unmatched_regions':0,'projection':'Equirectangular, standard parallel 46.5 N'}
(OUT/'boundary_metadata.json').write_text(json.dumps(boundary_metadata,indent=2))

# %% [markdown]
# ## 8. Save metadata
# We don't know which CASdatasets version the CSV came from, so we save its
# checksum. The split manifest is used again by the modeling scripts.

# %%
metadata={'input_name':DATA_PATH.name,'sha256':hashlib.sha256(DATA_PATH.read_bytes()).hexdigest(),
          'audit':audit,'split':split,'training':metrics,
          'versions':{'python':platform.python_version(),'pandas':pd.__version__,'numpy':np.__version__,
                      'matplotlib':matplotlib.__version__,'scikit_learn':sklearn.__version__},
          'casdatasets_package_version':'unknown',
          'processing':'all rows kept, IDpol as integer, no caps or imputation'}
(OUT/'metadata.json').write_text(json.dumps(metadata,indent=2))
print('EDA done. Tables, figures, split manifest and metadata saved to',OUT.resolve())
