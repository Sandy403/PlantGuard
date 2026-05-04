echo "dckr_pat_wvyWEUecmAn0Rsb7hzvScslKjd4" | docker login -u nightfury192 --password-stdin
docker push nightfury192/plant-disease-backend:v1.0
docker push nightfury192/plant-disease-frontend:v1.0
