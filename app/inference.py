import tensorflow as tf
from rdkit import Chem
from rdkit.Chem import Descriptors, rdFingerprintGenerator, MACCSkeys, rdMolDescriptors
import numpy as np
from joblib import load

class DataPreprocessor():
    def __init__(self, scaler_path):
        self.scaler = load(scaler_path)

    def smiles_to_maccs_fingerprint(self, mol):
        fp = MACCSkeys.GenMACCSKeys(mol)
        return np.array(fp)

    def smiles_to_morgan_fingerprint(self, mol):
        mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=4, fpSize=512, includeChirality=True)
        fp = mfpgen.GetFingerprint(mol)
        return np.array(fp)

    def get_fingerprint(self, mol):
        if mol:
            maccs = self.smiles_to_maccs_fingerprint(mol)
            morgan = self.smiles_to_morgan_fingerprint(mol)
        else:
            maccs = np.zeros(167)
            morgan = np.zeros(512)

        return np.concat([maccs, morgan])

    def get_mol_features(self, mol):
        if mol:
                return np.array(
                [
                    mol.GetNumAtoms(),
                    mol.GetNumHeavyAtoms(),
                    mol.GetNumBonds(),
                    Descriptors.MolWt(mol),
                    Descriptors.NumHDonors(mol),
                    Descriptors.NumHAcceptors(mol),
                    Descriptors.NumRotatableBonds(mol),
                    Descriptors.TPSA(mol),
                    Descriptors.MolLogP(mol),
                    Descriptors.NumAromaticRings(mol),
                    
                    Descriptors.FractionCSP3(mol),
                    Descriptors.BertzCT(mol),
                    Descriptors.LabuteASA(mol),
                    Descriptors.BalabanJ(mol),

                    Descriptors.NumAliphaticRings(mol),
                    Descriptors.NumSaturatedRings(mol),
                    rdMolDescriptors.CalcNumRings(mol),
                    
                    rdMolDescriptors.CalcNumHeteroatoms(mol),
                    
                    sum([
                        Descriptors.NumHDonors(mol) > 5,
                        Descriptors.NumHAcceptors(mol) > 10,
                        Descriptors.MolWt(mol) > 500,
                        Descriptors.MolLogP(mol) > 5
                    ])
                ])
        else:
            return np.zeros(19)
            
    
    def preprocess(self, smiles):
        mol = Chem.MolFromSmiles(smiles)
        
        mol_features = self.get_mol_features(mol)
        fp = self.get_fingerprint(mol)

        # scale mol_features
        mol_features = self.scaler.transform(mol_features.reshape(1, -1))

        return np.concat([fp, mol_features.reshape(-1)])

class ModelInfernce():
    def __init__(self, model_path, scaler_path):
        self.model = tf.keras.models.load_model(model_path)
        self.preprocessor = DataPreprocessor(scaler_path)

    def predict_from_smile(self, smiles):
        features = self.preprocessor.preprocess(smiles)
        predictions = self.model.predict(features.reshape(1, -1))

        tox_prob = predictions[0][0][0]
        ppdb_level = np.argmax(predictions[1][0])

        return {
            'tox': (bool(tox_prob > 0.4)),
            'ppdb_level': int(ppdb_level)
        }
