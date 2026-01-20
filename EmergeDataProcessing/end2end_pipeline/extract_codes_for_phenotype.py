import os, pandas as pd
import xml.etree.ElementTree as ET


data_dir="/lustre/isaac24/scratch/adas23/dbGapData/Emerge/EmergeTry3"

##----------------------
# Individual phenotypes
##------------------------
phenoname = 'ZOSTER'
casectl=pd.read_csv(
    os.path.join(data_dir,"phs001584.v2.pht009072.v2.p2.c1.eMERGE_III_HRC_CaseControl.GRU.txt.gz"),
    sep="\t", comment="#"
)
s=casectl[f"CASE_CONTROL_{phenoname}"].astype(str)
print("unique values (top 20 by count):")
print(s.value_counts(dropna=False).head(20))


##----------------------
# Attaching names to phenotype codes
##------------------------
xml_file = data_dir + "/phs001584.v2.pht009072.v2.eMERGE_III_HRC_CaseControl.data_dict.xml"
tree = ET.parse(xml_file)
root = tree.getroot()

rows = []

for variable in root.findall(".//variable"):
    name = variable.findtext("name")
    desc = variable.findtext("description")
    if name and name.startswith("CASE_CONTROL_"):
        rows.append({
            "variable": name,
            "disease_name": desc,
             "code_counts": casectl[name].astype(str).value_counts(dropna=False).to_dict()
        })

phenotype_table = pd.DataFrame(rows).sort_values("variable")
pd.set_option('display.max_columns',None)
pd.set_option('display.max_rows',None)
pd.set_option('display.max_colwidth',None)
pd.set_option('display.float_format','{:.3f}'.format)
phenotype_table.sort_values(by='variable', inplace=True)
print(phenotype_table)
print(phenotype_table.shape)
